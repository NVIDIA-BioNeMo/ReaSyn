# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import dataclasses
import functools
import os
import pathlib
import torch
import tempfile
# import editdistance
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist
from collections.abc import Iterable, Sequence

import joblib
import numpy as np
import torch
from sklearn.neighbors import BallTree
from tqdm.auto import tqdm

from .gpu_levenshtein import GpuLevenshtein
from .mol import FingerprintOption, Molecule, read_mol_file


@dataclasses.dataclass
class _QueryResult:
    index: int
    molecule: Molecule
    fingerprint: np.ndarray
    distance: float


def _fill_fingerprint(
    fp: np.memmap,
    offset: int,
    molecules: Iterable[Molecule],
    fp_option: FingerprintOption,
):
    os.sched_setaffinity(0, range(os.cpu_count() or 1))
    for i, mol in enumerate(molecules):
        fp[offset + i] = mol.get_fingerprint(fp_option).astype(np.uint8)


def compute_fingerprints(
    molecules: Sequence[Molecule],
    fp_option: FingerprintOption,
    batch_size: int = 1024,
) -> np.ndarray:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tempdir_s:
        temp_fname = pathlib.Path(tempdir_s) / "fingerprint"
        fp = np.memmap(
            str(temp_fname),
            dtype=np.uint8,
            mode="w+",
            shape=(len(molecules), fp_option.dim),
        )
        joblib.Parallel(n_jobs=joblib.cpu_count() // 2)(
            joblib.delayed(_fill_fingerprint)(
                fp=fp,
                offset=start,
                molecules=molecules[start : start + batch_size],
                fp_option=fp_option,
            )
            for start in tqdm(range(0, len(molecules), batch_size), desc="Fingerprint")
        )
        return np.array(fp)


def compute_fingerprints_nvmolkit(
    molecules: Sequence[Molecule],
    fp_option: FingerprintOption,
) -> np.ndarray:
    """Compute packed Morgan fingerprints on the GPU using nvmolkit.

    Unlike :func:`compute_fingerprints` (which returns a dense ``(N, n_bits)`` uint8
    bit matrix for the sklearn BallTree), this returns a *packed* ``(N, n_bits // 32)``
    uint32 array, one row per molecule and aligned with ``molecules``. The packed
    layout is what nvmolkit's ``crossTanimotoSimilarity`` consumes directly.
    """
    if fp_option.engine != "nvmolkit":
        raise ValueError(f"fp_option.engine must be 'nvmolkit', got '{fp_option.engine}'")
    if fp_option.type != "morgan":
        raise ValueError(f"nvmolkit engine only supports type='morgan', got '{fp_option.type}'")

    from nvmolkit.fingerprints import MorganFingerprintGenerator

    rdmols = [m._rdmol for m in molecules]
    invalid = [i for i, rdmol in enumerate(rdmols) if rdmol is None]
    if invalid:
        raise ValueError(
            f"{len(invalid)} invalid molecule(s) (first at index {invalid[0]}); "
            "cannot compute nvmolkit fingerprints without misaligning rows."
        )

    gen = MorganFingerprintGenerator(radius=fp_option.morgan_radius, fpSize=fp_option.morgan_n_bits)
    result = gen.GetFingerprints(rdmols)
    torch.cuda.synchronize()
    return result.torch().cpu().numpy().astype(np.uint32)


# nvMolKit's crossTanimotoSimilarity sizes a CUDA grid axis from the reference-set size; that
# axis is capped at 65535 blocks, so past ~1-2M rows the launch overflows and raises
# cudaErrorInvalidConfiguration (CUDA error 9). We chunk the index and merge a running top-k so
# retrieval scales to multi-million-BB catalogs. The threshold is set above every catalog we
# actually benchmark (ZINC 37k, Enamine 211k) so those still make a SINGLE call -> their numbers
# are unchanged. 250k is also safe under the smallest plausible block tile: Enamine (211,220)
# launches and eMolecules (5.06M) does not, implying a per-call limit of >= ~262k. Raise this if
# a larger chunk is confirmed to launch (fewer chunks = less per-query overhead).
_NVMOLKIT_INDEX_CHUNK = 250_000

# Edit-distance fallback for invalid SMILES: distances above this come back as cutoff + 1.
_EDIT_DISTANCE_CUTOFF = 10


class FingerprintIndex:
    def __init__(
        self,
        molecules: Iterable[Molecule],
        fp_option: FingerprintOption,
        packed_fp: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self._molecules = tuple(molecules)
        self._smiles = [m.csmiles for m in self._molecules]
        self._fp_option = fp_option
        # Two backends:
        #   rdkit    -> dense (N, dim) uint8 bit matrix + sklearn BallTree (L1 search).
        #   nvmolkit -> packed-only (N, dim // 32) uint32 words; no dense matrix, no BallTree
        #               (GPU Tanimoto search via query_nvmolkit).
        if fp_option.engine == "nvmolkit":
            self._fp = None
            self._tree = None
            self._packed_fp = self._init_packed_fingerprint(packed_fp)
        else:
            self._packed_fp = None
            self._fp = self._init_fingerprint()
            # Build the BallTree lazily on first query() (see below). GPU retrieval
            # (query_cuda / query_nvmolkit) never touches it, and building it eagerly over
            # multi-million-BB sets OOMs; keeping it None also keeps it out of the saved pickle.
            self._tree = None

    @property
    def molecules(self) -> tuple[Molecule, ...]:
        return self._molecules

    @property
    def fp_option(self) -> FingerprintOption:
        return self._fp_option

    def _init_fingerprint(self, batch_size: int = 1024) -> np.ndarray:
        return compute_fingerprints(
            molecules=self._molecules,
            fp_option=self._fp_option,
            batch_size=batch_size,
        )

    def _init_packed_fingerprint(self, packed_fp: np.ndarray | None) -> np.ndarray:
        """Validate/align packed nvmolkit fingerprints (from a .npy or computed on the fly)."""
        if packed_fp is None:
            packed_fp = compute_fingerprints_nvmolkit(self._molecules, self._fp_option)
        packed_fp = np.ascontiguousarray(packed_fp).astype(np.uint32, copy=False)
        n_words = self._fp_option.dim // 32
        if packed_fp.ndim != 2 or packed_fp.shape[0] != len(self._molecules):
            raise ValueError(
                f"packed fingerprints have shape {tuple(packed_fp.shape)}, expected "
                f"({len(self._molecules)}, {n_words}); the .npy must be row-aligned with "
                "read_mol_file(building_block_path)."
            )
        if packed_fp.shape[1] != n_words:
            raise ValueError(
                f"packed fingerprints have {packed_fp.shape[1]} words per row, expected "
                f"dim // 32 = {n_words} for morgan_n_bits={self._fp_option.dim}."
            )
        return packed_fp

    def _init_tree(self) -> BallTree:
        # Build in float32 instead of sklearn's default float64 to roughly halve the tree's memory
        # (it keeps its own (N, dim) copy of the data); a larger leaf_size trims node-centroid
        # overhead. Requires scikit-learn >= 1.3 for 32-bit tree support; multi-million-BB dense
        # indices still need tens of GB of RAM here (float32 copy is N * dim * 4 bytes).
        tree = BallTree(np.asarray(self._fp, dtype=np.float32), metric="manhattan", leaf_size=256)
        return tree

    def extend(self, other: "FingerprintIndex") -> None:
        """Append another index's molecules + fingerprints in place (used for --add_bb_path)."""
        if other._fp_option.engine != self._fp_option.engine:
            raise ValueError(
                f"Cannot extend a '{self._fp_option.engine}' index with a "
                f"'{other._fp_option.engine}' index; build the add-BB index with the same engine."
            )
        self._molecules = self._molecules + tuple(other._molecules)
        self._smiles = self._smiles + list(other._smiles)
        self.__dict__.pop("_gpu_levenshtein", None)
        self.__dict__.pop("_edit_distance_cache", None)
        if self._fp_option.engine == "nvmolkit":
            self._packed_fp = np.vstack([self._packed_fp, other._packed_fp])
        else:
            self._fp = np.vstack([self._fp, other._fp])

    def __getitem__(self, index: int) -> tuple[Molecule, np.ndarray]:
        fp = self._fp[index] if self._fp is not None else self._packed_fp[index]
        return self._molecules[index], fp

    def query(self, q: np.ndarray, k: int) -> list[list[_QueryResult]]:
        """
        Args:
            q: shape (bsz, ..., fp_dim)
        """
        bsz = q.shape[0]
        if self._tree is None:  # built on demand so it's never pickled into the saved index
            self._tree = self._init_tree()
        dist, idx = self._tree.query(q.reshape([-1, self._fp_option.dim]), k=k)
        dist = dist.reshape([bsz, -1])
        idx = idx.reshape([bsz, -1])
        results: list[list[_QueryResult]] = []
        for i in range(dist.shape[0]):
            res: list[_QueryResult] = []
            for j in range(dist.shape[1]):
                index = int(idx[i, j])
                res.append(
                    _QueryResult(
                        index=index,
                        molecule=self._molecules[index],
                        fingerprint=self._fp[index],
                        distance=dist[i, j],
                    )
                )
            results.append(res)
        return results

    @functools.cache
    def fp_cuda(self, device: torch.device) -> torch.Tensor:
        return torch.tensor(self._fp, dtype=torch.float, device=device)

    @torch.no_grad()
    def query_edit_distance(self, q: str, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The ``k`` index SMILES closest to ``q`` by Levenshtein distance, as ``(dist, idx)``.

        Runs on the GPU (``retrieval_device``) and caches results per query string, unless
        ``edit_distance_on_gpu`` is set to False: then it is the original rapidfuzz CPU scan,
        uncached. Both give identical distances; ties at the k-th distance may resolve to
        different index entries.
        """
        k = min(k, len(self._smiles))
        lev = self._edit_distance_backend()
        if lev is None or not q.isascii():
            # pwdist = torch.Tensor([editdistance.eval(q, s) for s in self._smiles])
            pwdist = torch.Tensor(cdist([q], self._smiles, scorer=Levenshtein.distance,
                                        score_cutoff=_EDIT_DISTANCE_CUTOFF, workers=-1)[0])
            return torch.topk(pwdist, k=k, dim=0, largest=False)
        cache = self.__dict__.setdefault("_edit_distance_cache", {})
        if (q, k) not in cache:
            dist_t, idx_t = torch.topk(lev.distances(q).float(), k=k, dim=0, largest=False)
            cache[(q, k)] = (dist_t.cpu(), idx_t.cpu())
        return cache[(q, k)]

    def _edit_distance_backend(self) -> GpuLevenshtein | None:
        """GPU edit-distance engine (built on first use), or None for the CPU path."""
        if not getattr(self, "edit_distance_on_gpu", True) or not torch.cuda.is_available():
            return None
        if "_gpu_levenshtein" not in self.__dict__:
            try:
                lev = GpuLevenshtein(self._smiles, self._retrieval_device(), _EDIT_DISTANCE_CUTOFF)
            except UnicodeEncodeError:  # non-ASCII index SMILES: keep the CPU path
                lev = None
            self._gpu_levenshtein = lev
        return self._gpu_levenshtein

    @torch.no_grad()
    def query_cuda(self, q: torch.Tensor | str, k: int) -> list[list[_QueryResult]]:
        if isinstance(q, str):  # if mol is invalid, use edit distance instead
            bsz = 1
            dist_t, idx_t = self.query_edit_distance(q, k)
        else:
            bsz = q.size(0)
            q = q.reshape([-1, self._fp_option.dim])
            pwdist = torch.cdist(self.fp_cuda(q.device), q, p=1)  # (n_mols, n_queries)
            dist_t, idx_t = torch.topk(pwdist, k=k, dim=0, largest=False)  # (k, n_queries)
        dist = dist_t.t().reshape([bsz, -1]).cpu().numpy()
        idx = idx_t.t().reshape([bsz, -1]).cpu().numpy()

        results: list[list[_QueryResult]] = []
        for i in range(dist.shape[0]):
            res: list[_QueryResult] = []
            for j in range(dist.shape[1]):
                index = int(idx[i, j])
                res.append(
                    _QueryResult(
                        index=index,
                        molecule=self._molecules[index],
                        fingerprint=self._fp[index],
                        distance=dist[i, j],
                    )
                )
            results.append(res)
        return results

    def _retrieval_device(self, fallback: torch.device | None = None) -> torch.device:
        """Device for nvmolkit retrieval; workers set ``retrieval_device`` to their GPU."""
        dev = getattr(self, "retrieval_device", None)
        if dev is not None:
            return torch.device(dev)
        if fallback is not None:
            return torch.device(fallback)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @functools.cache
    def packed_fp_cuda(self, device: torch.device) -> torch.Tensor:
        # crossTanimotoSimilarity accepts int32/uint32; view the uint32 bits as int32 for
        # broad torch compatibility (the 32-bit pattern is identical either way).
        packed = self._packed_fp
        if packed.dtype != np.int32:
            packed = packed.view(np.int32)
        return torch.as_tensor(packed, device=device)

    @torch.no_grad()
    def query_nvmolkit(self, q: torch.Tensor | str, k: int) -> list[list[_QueryResult]]:
        """GPU Tanimoto nearest-neighbor search via nvMolKit (drop-in for query_cuda).

        ``distance = 1 - tanimoto`` so smaller means more similar, matching the
        ``1 / (distance + 0.1)`` scoring in ``get_reactants``. The string branch mirrors
        ``query_cuda``'s edit-distance fallback for invalid molecules (no nvMolKit needed).
        """
        if isinstance(q, str):  # invalid molecule -> edit distance (identical to query_cuda)
            bsz = 1
            dist_t, idx_t = self.query_edit_distance(q, k)
        else:
            from nvmolkit.fingerprints import pack_fingerprint
            from nvmolkit.similarity import crossTanimotoSimilarity

            device = self._retrieval_device(fallback=q.device if q.is_cuda else None)
            bsz = q.size(0)
            q_bits = q.reshape([-1, self._fp_option.dim]).to(device=device).bool()
            q_packed = pack_fingerprint(q_bits)  # (n_queries, dim // 32) int32
            index_packed = self.packed_fp_cuda(device)  # (N, dim // 32) int32
            n_index = index_packed.shape[0]
            k = min(k, n_index)
            if n_index <= _NVMOLKIT_INDEX_CHUNK:
                sim = crossTanimotoSimilarity(index_packed, q_packed).torch()  # (N, n_queries)
                sim_t, idx_t = torch.topk(sim, k=k, dim=0, largest=True)  # (k, n_queries)
            else:
                # Chunk the reference set to stay under nvMolKit's grid-launch limit, keeping a
                # running global top-k across chunks (identical result to a single call).
                sim_t = idx_t = None
                for start in range(0, n_index, _NVMOLKIT_INDEX_CHUNK):
                    end = min(start + _NVMOLKIT_INDEX_CHUNK, n_index)
                    sim_c = crossTanimotoSimilarity(index_packed[start:end].contiguous(), q_packed).torch()
                    s_c, i_c = torch.topk(sim_c, k=min(k, end - start), dim=0, largest=True)
                    i_c = i_c + start  # chunk-local -> global row index
                    if sim_t is None:
                        sim_t, idx_t = s_c, i_c
                    else:
                        s_cat = torch.cat([sim_t, s_c], dim=0)
                        i_cat = torch.cat([idx_t, i_c], dim=0)
                        sim_t, sel = torch.topk(s_cat, k=k, dim=0, largest=True)
                        idx_t = torch.gather(i_cat, 0, sel)
            dist_t = 1.0 - sim_t

        dist = dist_t.t().reshape([bsz, -1]).cpu().numpy()
        idx = idx_t.t().reshape([bsz, -1]).cpu().numpy()

        results: list[list[_QueryResult]] = []
        for i in range(dist.shape[0]):
            res: list[_QueryResult] = []
            for j in range(dist.shape[1]):
                index = int(idx[i, j])
                res.append(
                    _QueryResult(
                        index=index,
                        molecule=self._molecules[index],
                        fingerprint=self._packed_fp[index],
                        distance=dist[i, j],
                    )
                )
            results.append(res)
        return results


def create_fingerprint_index_cache(
    molecule_path: pathlib.Path,
    cache_path: pathlib.Path,
    fp_option: FingerprintOption,
    packed_fp_path: pathlib.Path | None = None,
):
    mols = list(read_mol_file(molecule_path))
    packed_fp = None
    if fp_option.engine == "nvmolkit" and packed_fp_path is not None:
        packed_fp = np.load(packed_fp_path)
    fpindex = FingerprintIndex(mols, fp_option=fp_option, packed_fp=packed_fp)
    # protocol >= 4 is required to pickle the BallTree's data array once it exceeds 4 GB
    # (e.g. the ~43 GB float32 copy for multi-million-BB dense indices).
    torch.save(fpindex, cache_path, pickle_protocol=4)
    return fpindex


def create_fingerprint_npy_cache(
    molecule_path: pathlib.Path,
    cache_path: pathlib.Path,
    fp_option: FingerprintOption,
) -> np.ndarray:
    """Read molecules, compute packed nvmolkit fingerprints on GPU, and save them as ``.npy``.

    Row ``i`` of the saved array is the packed fingerprint of the ``i``-th molecule
    read from ``molecule_path`` (same order as :func:`read_mol_file`), so it can later
    be mapped back to building blocks for nvmolkit nearest-neighbor search.
    """
    mols = list(read_mol_file(molecule_path))
    fps = compute_fingerprints_nvmolkit(mols, fp_option=fp_option)
    np.save(cache_path, fps)
    return fps
