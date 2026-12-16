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
import hashlib
import multiprocessing as mp
import os
import pathlib
from collections.abc import Iterable, Sequence
from functools import cache, cached_property, partial
from typing import Literal, overload
import ast

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs
from rdkit.Chem.Pharm2D import Generate as Generate2D
from rdkit.Chem.Pharm2D import Gobbi_Pharm2D
from rdkit.Chem.Scaffolds import MurckoScaffold
from tqdm.auto import tqdm
RDLogger.DisableLog('rdApp.*')

from .featurize import tokenize_smiles


@dataclasses.dataclass(frozen=True, eq=True, unsafe_hash=True)
class FingerprintOption:
    type: str = "morgan"
    # Morgan
    morgan_radius: int = 2
    morgan_n_bits: int = 256
    # RDKit
    rdkit_fp_size: int = 2048
    # Compute backend: "rdkit" (CPU, dense per-bit vectors) or "nvmolkit" (GPU, packed 32-bit words)
    engine: str = "rdkit"

    def __post_init__(self):
        supported_types = ("morgan", "rdkit", "gobbi_pharm2d", 'morgan_isomeric')
        if self.type not in supported_types:
            raise ValueError(f"Unsupported fingerprint type: {self.type}")
        supported_engines = ("rdkit", "nvmolkit")
        if self.engine not in supported_engines:
            raise ValueError(f"Unsupported fingerprint engine: {self.engine}. Choose from {supported_engines}")
        if self.engine == "nvmolkit":
            # nvmolkit only implements plain Morgan with a fixed set of bit sizes.
            if self.type != "morgan":
                raise ValueError(f"nvmolkit engine only supports type='morgan', got '{self.type}'")
            if self.morgan_n_bits not in (128, 256, 512, 1024, 2048):
                raise ValueError(
                    f"nvmolkit engine requires morgan_n_bits in {{128, 256, 512, 1024, 2048}}, got {self.morgan_n_bits}"
                )

    @classmethod
    def morgan_for_tanimoto_similarity(cls):
        return FingerprintOption(
            type="morgan",
            morgan_radius=2,
            morgan_n_bits=4096,
        )

    @classmethod
    def gobbi_pharm2d(cls):
        return FingerprintOption(
            type="gobbi_pharm2d",
        )

    @classmethod
    def morgan_for_building_blocks(cls):
        return FingerprintOption(
            type="morgan",
            morgan_radius=2,
            morgan_n_bits=256,
        )

    @classmethod
    def rdkit(cls):
        return FingerprintOption(
            type="rdkit",
        )

    @property
    def dim(self) -> int:
        if self.type == "morgan" or self.type == 'morgan_isomeric':
            return self.morgan_n_bits
        elif self.type == "rdkit":
            return self.rdkit_fp_size
        elif self.type == "gobbi_pharm2d":
            return 39972
        raise ValueError(f"Unsupported fingerprint type: {self.type}")


class Molecule:
    def __init__(self, smiles: str) -> None:
        super().__init__()
        self._smiles = smiles.strip()

    @classmethod
    def from_rdmol(cls, rdmol: Chem.Mol) -> "Molecule":
        return cls(Chem.MolToSmiles(rdmol))

    def __getstate__(self):
        return self._smiles

    def __setstate__(self, state):
        self._smiles = state

    @property
    def smiles(self) -> str:
        return self._smiles

    @cached_property
    def _rdmol(self):
        return Chem.MolFromSmiles(self._smiles)

    @cached_property
    def _rdmol_no_hs(self):
        return Chem.RemoveHs(self._rdmol)

    @cached_property
    def is_valid(self) -> bool:
        return self._rdmol is not None

    @cached_property
    def csmiles(self) -> str:
        return Chem.MolToSmiles(self._rdmol, canonical=True, isomericSmiles=False)

    @cached_property
    def csmiles_isomeric(self) -> str:
        return Chem.MolToSmiles(self._rdmol, canonical=True, isomericSmiles=True)

    @cached_property
    def num_atoms(self) -> int:
        return self._rdmol.GetNumAtoms()

    def __hash__(self) -> int:
        return hash(self._smiles)

    def __eq__(self, __value: object) -> bool:
        return isinstance(__value, Molecule) and self.csmiles == __value.csmiles

    @cached_property
    def major_molecule(self) -> "Molecule":
        if "." in self.smiles:
            segs = self.smiles.split(".")
            segs.sort(key=lambda a: -len(a))
            return Molecule(segs[0])
        return self

    def tokenize_csmiles(self) -> torch.Tensor:
        return torch.tensor(tokenize_smiles(self.csmiles), dtype=torch.long)

    def tokenize_csmiles_isomeric(self) -> torch.Tensor:
        return torch.tensor(tokenize_smiles(self.csmiles_isomeric), dtype=torch.long)

    @overload
    def get_fingerprint(self, option: FingerprintOption) -> np.ndarray:
        ...

    @overload
    def get_fingerprint(self, option: FingerprintOption, as_bitvec: Literal[True]) -> Sequence[Literal[0, 1]]:
        ...

    @overload
    def get_fingerprint(self, option: FingerprintOption, as_bitvec: Literal[False]) -> np.ndarray:
        ...

    def get_fingerprint(self, option: FingerprintOption, as_bitvec: bool = False):
        return self._get_fingerprint(option, as_bitvec)  # work-around for mypy check

    @cache
    def _get_fingerprint(self, option: FingerprintOption, as_bitvec: bool):
        if option.type == "morgan":
            bit_vec = AllChem.GetMorganFingerprintAsBitVect(self._rdmol, option.morgan_radius, option.morgan_n_bits)
        elif option.type == "morgan_isomeric":
            bit_vec = AllChem.GetMorganFingerprintAsBitVect(self._rdmol, option.morgan_radius, option.morgan_n_bits, useChirality=True)
        elif option.type == "rdkit":
            bit_vec = Chem.RDKFingerprint(self._rdmol, fpSize=option.rdkit_fp_size)
        elif option.type == "gobbi_pharm2d":
            bit_vec = DataStructs.cDataStructs.ConvertToExplicit(
                Generate2D.Gen2DFingerprint(self._rdmol, Gobbi_Pharm2D.factory)
            )
        else:
            raise ValueError(f"Unsupported fingerprint type: {option.type}")

        if as_bitvec:
            return bit_vec
        feat = np.zeros((1,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(bit_vec, feat)
        return feat

    @cached_property
    def scaffold(self) -> "Molecule":
        s = Molecule.from_rdmol(MurckoScaffold.GetScaffoldForMol(self._rdmol))
        if not s.is_valid:
            s = self
        return s

    def tanimoto_similarity(self, other: "Molecule", fp_option: FingerprintOption) -> float:
        fp1 = self.get_fingerprint(fp_option, as_bitvec=True)
        fp2 = other.get_fingerprint(fp_option, as_bitvec=True)
        return DataStructs.TanimotoSimilarity(fp1, fp2)

    def dice_similarity(self, other: "Molecule", fp_option: FingerprintOption) -> float:
        fp1 = self.get_fingerprint(fp_option, as_bitvec=True)
        fp2 = other.get_fingerprint(fp_option, as_bitvec=True)
        return DataStructs.DiceSimilarity(fp1, fp2)

    @cache
    def sim(
        self,
        other: "Molecule",
        fp_option: FingerprintOption = FingerprintOption.morgan_for_tanimoto_similarity(),
    ) -> float:
        return self.tanimoto_similarity(other, fp_option)

    @cached_property
    def csmiles_md5(self) -> bytes:
        return hashlib.md5(self.csmiles.encode()).digest()

    @cached_property
    def csmiles_sha256(self) -> bytes:
        return hashlib.sha256(self.csmiles.encode()).digest()


def _canonicalize_rdmol(rdmol: Chem.Mol | None, major_only: bool) -> Molecule | None:
    if rdmol is None:
        return None
    mol = Molecule.from_rdmol(rdmol)
    if major_only:
        mol = mol.major_molecule
    # Extracting the largest dot-separated component can still produce
    # an RDKit-invalid fragment for unusual catalog records.  Skip it
    # before canonicalization instead of aborting the entire import.
    if not mol.is_valid:
        return None
    return mol


def _canonicalize_smiles_chunk(lines: list[str], major_only: bool) -> list[tuple[str, str]]:
    out = []
    for line in lines:
        # Same record parsing as Chem.SmilesMolSupplier defaults: first space/tab field is the SMILES.
        fields = line.split()
        if not fields:
            continue
        mol = _canonicalize_rdmol(Chem.MolFromSmiles(fields[0]), major_only)
        if mol is not None:
            out.append((mol.smiles, mol.csmiles_isomeric))
    return out


def _read_smiles_file_parallel(
    path: pathlib.Path,
    major_only: bool,
    num_workers: int,
    show_pbar: bool,
    pbar_fn,
    chunk_size: int = 10_000,
) -> Iterable[tuple[str, str]]:
    with open(path) as fh:
        lines = fh.read().splitlines()[1:]  # first line is the title, as in SmilesMolSupplier
    chunks = [lines[i : i + chunk_size] for i in range(0, len(lines), chunk_size)]
    del lines
    # fork: workers only run RDKit, and inherit the module state without re-importing torch.
    ctx = mp.get_context("fork")
    with ctx.Pool(num_workers) as pool:
        results = pool.imap(partial(_canonicalize_smiles_chunk, major_only=major_only), chunks)
        pbar = pbar_fn(total=sum(len(c) for c in chunks)) if show_pbar else None
        for chunk, result in zip(chunks, results):
            yield from result
            if pbar is not None:
                pbar.update(len(chunk))
        if pbar is not None:
            pbar.close()


def read_mol_file(
    path: os.PathLike,
    major_only: bool = True,
    drop_duplicates: bool = True,
    show_pbar: bool = True,
    smiles_col: str | None = None,
    pbar_fn=partial(tqdm, desc="Reading"),
    num_workers: int | None = None,
    parallel_min_bytes: int = 10_000_000,
) -> Iterable[Molecule]:
    """Read, canonicalize and deduplicate molecules from a .sdf/.smi/.txt/.csv file.

    ``.smi``/``.txt`` files of at least ``parallel_min_bytes`` are canonicalized across
    ``num_workers`` processes (default: all available CPUs; ``1`` disables it). The yielded
    molecules and their order are the same as the single-process path.
    """
    path = pathlib.Path(path)
    if num_workers is None:
        num_workers = len(os.sched_getaffinity(0))
    if (
        num_workers > 1
        and path.suffix in (".smi", ".txt")
        and path.stat().st_size >= parallel_min_bytes
    ):
        visited_p: set[str] = set()
        for smiles, csmiles in _read_smiles_file_parallel(path, major_only, num_workers, show_pbar, pbar_fn):
            if drop_duplicates and csmiles in visited_p:
                continue
            mol = Molecule(smiles)
            mol.__dict__["csmiles"] = csmiles  # prefill the cached_property
            yield mol
            visited_p.add(csmiles)
        return

    if path.suffix == ".sdf":
        f = Chem.SDMolSupplier(str(path))
    elif path.suffix == ".smi" or path.suffix == ".txt":
        f = Chem.SmilesMolSupplier(str(path))
    elif path.suffix == ".csv":
        df = pd.read_csv(path)
        if smiles_col is None:
            if "smiles" in df.columns:
                smiles_col = "smiles"
            elif "SMILES" in df.columns:
                smiles_col = "SMILES"
            else:
                raise ValueError(f"Cannot find SMILES column in {path}")
        f = (Chem.MolFromSmiles(smiles) for smiles in df[smiles_col])
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    visited: set[str] = set()
    if show_pbar:
        f_iter = pbar_fn(f)
    else:
        f_iter = f
    for rdmol in f_iter:
        mol = _canonicalize_rdmol(rdmol, major_only)
        if mol is None:
            continue
        canonical_smiles = mol.csmiles_isomeric
        if drop_duplicates and canonical_smiles in visited:
            continue
        yield mol
        visited.add(canonical_smiles)
