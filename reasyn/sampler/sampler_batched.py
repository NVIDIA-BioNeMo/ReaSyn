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

"""Batched autoregressive sampler.

``sampler.Sampler`` runs one molecule at a time, iterating its active-state beam in a
Python loop and issuing a batch-1 decoder forward (and a batch-1 retrieval query) per state.
``BatchedSampler`` drives ``M`` molecules concurrently: at every decode step it gathers the
active states across *all* molecules into a single padded batch, decodes it in one pass
(``BatchedIncrementalDecoder``, or the eager ``ReaSyn.sample_batch`` when the model's KV cache
is disabled), rolls out building-block SMILES for the whole batch at once, and issues a single
batched retrieval query. Only the GPU-bound work is batched -- the per-state CPU bookkeeping
(stack pushes, the ``factor`` expansion, dedup) is reused verbatim from the single-molecule
sampler, so search semantics are preserved.

Each molecule keeps its own ``sampler.Sampler`` instance for state and bookkeeping; the
batched driver only supplants the model/retrieval calls.
"""

import copy
from multiprocessing.synchronize import Lock

import numpy as np
import torch

from reasyn.chem.fpindex import FingerprintIndex
from reasyn.chem.matrix import ReactantReactionMatrix
from reasyn.chem.mol import Molecule
from reasyn.chem.featurize import decode_smiles, TokenType
from reasyn.data.common import featurize_stack
from reasyn.sampler.sampler import Sampler
from reasyn.utils.sample_utils import (
    PRODUCT_LIMIT,
    TimeLimit,
    State,
    get_reactants_batch,
    get_reactions,
    get_sub_stacks,
)

# Extra decode positions reserved per row beyond the prefix for the building-block SMILES
# rollout. Building-block SMILES are far shorter than this in practice; it only bounds the
# KV-cache allocation so it does not have to span the full decoder context every step.
ROLLOUT_MARGIN = 128


class _EagerBatchDecoder:
    """Drop-in for ``BatchedIncrementalDecoder`` when the KV cache is disabled.

    Same ``configure`` / ``set_batch`` / ``prefill`` / ``step`` interface, but nothing is
    cached: every call reruns each row's full prefix through the model's own fp32 decoder
    (``ReaSyn.sample_batch``).
    """

    def __init__(self, model) -> None:
        self.model = model
        self.device = next(iter(model.parameters())).device
        self._Lcap = 0

    def configure(self, Bcap: int, Lcap: int, Scap: int) -> None:
        self._Lcap = Lcap

    def set_targets(self, code: torch.Tensor, code_padding_mask: torch.Tensor | None) -> None:
        self._tgt_code = code
        self._tgt_code_padding_mask = code_padding_mask

    def set_batch(self, mol_ids: torch.Tensor) -> None:
        super().set_batch(self._tgt_code[mol_ids], self._tgt_code_padding_mask[mol_ids])

    def prefill(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        B, Lp = tokens.shape
        self._tokens = torch.zeros(B, self._Lcap, dtype=torch.long, device=self.device)
        self._tokens[:, :Lp] = tokens
        self.cursor = lengths.clone()
        return self._logits()

    def step(self, tokens: torch.Tensor) -> torch.Tensor:
        rows = torch.arange(tokens.size(0), device=self.device)
        # Finished rows keep stepping past the buffer end; their output is ignored.
        pos = self.cursor.clamp(max=self._Lcap - 1)
        self._tokens[rows, pos] = tokens
        self.cursor = pos + 1
        return self._logits()

    def _logits(self) -> torch.Tensor:
        L = int(self.cursor.max())
        positions = torch.arange(L, device=self.device)
        return self.model.sample_batch(
            code=self._code,
            code_padding_mask=self._code_padding_mask,
            tokens=self._tokens[:, :L],
            token_padding_mask=positions[None, :] >= self.cursor[:, None],
            last_idx=self.cursor - 1,
        )


class BatchedSampler:
    # Per-molecule sampler that owns each target's states and bookkeeping.
    sampler_cls = Sampler
    # Extra featurize_stack options for the model's token scheme.
    featurize_kwargs: dict = {}

    def __init__(
        self,
        fpindex: FingerprintIndex,
        rxn_matrix: ReactantReactionMatrix,
        mols: list[Molecule],
        model,
        factor: int = 16,
        max_active_states: int = 256,
        exact_break: bool = True,
        mols_to_filter=None,
        filter_sim: float = 0.8,
        max_batch_states: int = 0,
        repair_smiles: bool = True,
        abort_truncated: bool = True,
    ) -> None:
        self._fpindex = fpindex
        self._rxn_matrix = rxn_matrix
        self.model = model
        self.device = next(iter(self.model.parameters())).device
        # 0 means "no cap": every gathered state goes through one forward.
        self._max_batch_states = max_batch_states if max_batch_states and max_batch_states > 0 else None
        # Repair invalid building-block SMILES that the model finished (emitted MOL_END) before
        # retrieval, instead of sending them to the edit-distance fallback.
        self._repair_smiles = repair_smiles
        # Abort states whose building-block rollout hit the decoder context before MOL_END,
        # instead of retrieving a substitute for the cut-off SMILES.
        self._abort_truncated = abort_truncated

        self.samplers: list[Sampler] = [
            self.sampler_cls(
                fpindex=fpindex,
                rxn_matrix=rxn_matrix,
                mol=mol,
                model=model,
                factor=factor,
                max_active_states=max_active_states,
                exact_break=exact_break,
                mols_to_filter=mols_to_filter,
                filter_sim=filter_sim,
            )
            for mol in mols
        ]
        for s in self.samplers:
            s._done = False
        self._sampler_index = {id(s): i for i, s in enumerate(self.samplers)}

        # Upper bound on the batch a single decode step ever sees: every molecule can contribute
        # up to ``max_active_states`` rows, capped by ``max_batch_states`` when set. The batched
        # decoder captures its step graphs against this so replays never miss a shape bucket.
        self._batch_cap = len(self.samplers) * max_active_states
        if self._max_batch_states:
            self._batch_cap = min(self._batch_cap, self._max_batch_states)
        self._batch_cap = max(1, self._batch_cap)

        self._inc = self._make_decoder()
        self._encode_targets()

    # -- setup ------------------------------------------------------------------

    def _make_decoder(self):
        """Batched KV-cached incremental decoder. The reduced-precision weight copies are
        expensive to build, so cache one on the model and reuse it across every micro-batch
        this worker handles."""
        if not self.model.use_kv_cache:
            return _EagerBatchDecoder(self.model)
        inc = self.model._batched_inc
        if inc is None:
            from reasyn.models.kv_cache import BatchedIncrementalDecoder
            inc = BatchedIncrementalDecoder(
                self.model,
                use_cuda_graph=self.model.use_cuda_graph,
                dtype=self.model.decode_dtype,
            )
            self.model._batched_inc = inc
        return inc

    def _bind_rows(self, mol_ids: torch.Tensor) -> None:
        self._inc.set_batch(mol_ids)

    def _encode_targets(self) -> None:
        """Encode every target molecule in a single batched encoder forward and hand each
        per-molecule ``Sampler`` its own (padded) ``code`` row so the lazy per-molecule
        encode never runs."""
        smiles_list = [s._smiles[0] for s in self.samplers]  # each (S_i,) on device
        max_len = max(int(t.size(0)) for t in smiles_list)
        batch = torch.zeros(len(smiles_list), max_len, dtype=torch.long, device=self.device)
        for i, t in enumerate(smiles_list):
            batch[i, : t.size(0)] = t
        with torch.no_grad():
            code, code_padding_mask = self.model.encoder(batch)
        self._code = code
        self._code_padding_mask = code_padding_mask
        for i, s in enumerate(self.samplers):
            s.__dict__["code"] = (self._code[i : i + 1], self._code_padding_mask[i : i + 1])

        # Each target's code prefix costs a full pass through the decoder stack, so run it once
        # per molecule here; rows then just copy their molecule's K/V in.
        self._inc.set_targets(self._code, self._code_padding_mask)

    # -- evolve loop ------------------------------------------------------------

    def evolve(
        self,
        gpu_lock: Lock | None = None,
        time_limit: TimeLimit | None = None,
        max_evolve_steps: float = 8,
        num_cycles: int = 1,
    ) -> None:
        for i in range(num_cycles * 2):
            if time_limit is not None and time_limit.exceeded():
                break

            sampling_direction = "bu" if i % 2 == 0 else "td"
            
            # Per-molecule cycle setup (pure CPU/numpy), mirroring Sampler.evolve.
            for s in self.samplers:
                if s._done:
                    continue
                if s.exact_break and max([st.score for st in s._finished] or [-1]) == 1.0:
                    s._done = True
                    continue
                s._finished.sort(key=lambda st: st.score, reverse=True)

                if s._finished:
                    finished = [st for st in s._finished if st.stack.count_reactions()]
                    if finished:
                        scores = np.array([st.score for st in finished])
                        if scores.sum() == 0:
                            scores = np.ones_like(scores)
                        scores = scores / scores.sum()
                        s._active = []
                        for _ in range(s._max_active_states):
                            stack_to_repredict = np.random.choice(finished, p=scores).stack
                            sub_stack = get_sub_stacks(
                                stack=stack_to_repredict,
                                num_samples=1,
                                topdown=sampling_direction == "td",
                            )[0]
                            s._active.append(State(sub_stack))

            for _ in range(int(max_evolve_steps)):
                if time_limit is not None and time_limit.exceeded():
                    break
                self._evolve_singlestep_batched(
                    gpu_lock=gpu_lock,
                    time_limit=time_limit,
                    sampling_direction=sampling_direction,
                )
                for s in self.samplers:
                    if not s._done and s.exact_break and \
                            max([st.score for st in s._finished] or [-1]) == 1.0:
                        s._done = True
                if all(s._done for s in self.samplers):
                    break

            for s in self.samplers:
                s._finished.sort(key=lambda st: st.score, reverse=True)

    # -- batched single step ----------------------------------------------------

    def _evolve_singlestep_batched(
        self,
        gpu_lock: Lock | None = None,
        time_limit: TimeLimit | None = None,
        sampling_direction: str = "bu",
    ) -> None:
        # Gather the active states across every not-done molecule.
        infos = []  # (sampler, base_state, tokens_1d)
        for s in self.samplers:
            if s._done or len(s._active) == 0:
                continue
            for base_state in s._active:
                feat = featurize_stack(
                    base_state.stack,
                    end_token=False,
                    sampling_direction=sampling_direction,
                    **self.featurize_kwargs,
                )
                tokens = feat["tokens"].to(self.device)
                if sampling_direction == "bu" and len(tokens) == 1:
                    tokens = torch.hstack(
                        [tokens, torch.tensor([TokenType.MOL_START], device=self.device)]
                    )
                infos.append((s, base_state, tokens))

        if not infos:
            return

        if gpu_lock is not None:
            gpu_lock.acquire()
        try:
            types, items = self._predict_batch(infos, sampling_direction)
        finally:
            if gpu_lock is not None:
                gpu_lock.release()

        # Per-molecule local result buffers, then finalize each participating sampler once.
        finished_m: dict[int, list[State]] = {}
        next_m: dict[int, list[State]] = {}
        touched: dict[int, Sampler] = {}
        for (s, base_state, _tokens), sampled_type, sampled_item in zip(infos, types, items):
            key = id(s)
            touched[key] = s
            finished_m.setdefault(key, [])
            next_m.setdefault(key, [])
            self._expand_state(
                sampler=s,
                base_state=base_state,
                sampled_type=sampled_type,
                sampled_item=sampled_item,
                sampling_direction=sampling_direction,
                finished_m=finished_m[key],
                next_m=next_m[key],
            )

        for key, s in touched.items():
            del s._active
            s._active = next_m[key]
            s._sort_states()
            finished = finished_m[key]
            if sampling_direction == "td":
                [state.stack.final_seq_topdown(product_limit=PRODUCT_LIMIT) for state in finished]
            s._add_finished_states(finished)

    # -- batched prediction -----------------------------------------------------

    @torch.no_grad()
    def _predict_batch(self, infos, sampling_direction: str):
        """Return ``(types, items)`` aligned with ``infos``.

        ``types[i]`` is one of ``'BB' | 'RXN' | 'END' | 'ABORTED'`` and ``items[i]`` is the
        matching sorted candidate list (or ``None``). GPU work is chunked to at most
        ``max_batch_states`` rows per forward to bound memory.
        """
        n = len(infos)
        types: list[str] = [None] * n
        items: list[object] = [None] * n

        # Aborted rows (prefix longer than the decoder context) never touch the GPU.
        live_idx = []
        for i, (_s, _bs, tokens) in enumerate(infos):
            if tokens.size(0) > self.model.max_len:
                types[i] = "ABORTED"
                items[i] = None
            else:
                live_idx.append(i)

        cap = self._max_batch_states or len(live_idx) or 1
        for start in range(0, len(live_idx), cap):
            chunk_idx = live_idx[start : start + cap]
            self._predict_chunk([infos[i] for i in chunk_idx], sampling_direction, chunk_idx, types, items)
        return types, items

    def _predict_chunk(self, chunk, sampling_direction, chunk_idx, types, items) -> None:
        temperature_token = 0.1
        B = len(chunk)
        tok_list = [tokens for (_s, _bs, tokens) in chunk]
        lengths = torch.tensor([t.size(0) for t in tok_list], device=self.device)
        Lp = int(lengths.max())

        tok_buf = torch.zeros(B, Lp, dtype=torch.long, device=self.device)
        for j, t in enumerate(tok_list):
            tok_buf[j, : t.size(0)] = t

        mol_ids = torch.tensor(
            [self._sampler_index[id(chunk[j][0])] for j in range(B)], device=self.device
        )

        # Prefill the KV cache with each state's prefix; logits are for the first generated token.
        dec = self._inc
        Lcap = min(self.model.max_len, Lp + ROLLOUT_MARGIN)
        dec.configure(self._batch_cap, Lcap, self._code.size(1))
        self._bind_rows(mol_ids)
        logits = dec.prefill(tok_buf, lengths)  # (B, vocab)

        # First token in top-down mode (empty stack) must be a reaction.
        if sampling_direction == "td":
            enforce = lengths == 1
            if bool(enforce.any()):
                logits[enforce, : TokenType.RXN_MIN] = -torch.inf

        first_tok = torch.multinomial(
            torch.softmax(logits / temperature_token, dim=-1), num_samples=1
        )[:, 0]  # (B,)

        input_last = torch.tensor([int(t[-1]) for t in tok_list], device=self.device)
        is_bb = (first_tok == TokenType.MOL_START) | (input_last == TokenType.MOL_START)
        is_rxn = (~is_bb) & (first_tok >= TokenType.RXN_MIN)

        # RXN candidates come straight from the first-token logits.
        for j in range(B):
            if bool(is_rxn[j]):
                gi = chunk_idx[j]
                types[gi] = "RXN"
                items[gi] = get_reactions(
                    logits[j, TokenType.RXN_MIN : TokenType.RXN_MAX + 1],
                    rxn_matrix=self._rxn_matrix,
                )

        # Batched, KV-cached building-block SMILES rollout: advance the whole batch one token at
        # a time off the shared cache (non-BB rows are marked done and their output ignored).
        bb_local = [j for j in range(B) if bool(is_bb[j])]
        if bb_local:
            bb_tokens = {j: [int(first_tok[j])] for j in bb_local}
            done = [not bool(is_bb[j]) for j in range(B)]
            for j in bb_local:
                if int(first_tok[j]) == TokenType.MOL_END:
                    done[j] = True
            cur = first_tok.clone()
            # Each row stops at its own context limit, as in the per-molecule sampler, not at the
            # longest prefix in the chunk. Finished rows keep stepping; the decoders clamp their
            # write position and their output is ignored.
            row_steps = (Lcap - 1 - lengths).tolist()
            for j in bb_local:
                if row_steps[j] <= 0:
                    done[j] = True
            steps = 0
            while not all(done):
                nxt_logits = dec.step(cur)  # writes cur at each cursor, returns next-token logits
                nxt = torch.multinomial(
                    torch.softmax(nxt_logits / temperature_token, dim=-1), num_samples=1
                )[:, 0]
                steps += 1
                for j in bb_local:
                    if done[j]:
                        continue
                    nt = int(nxt[j])
                    bb_tokens[j].append(nt)
                    if nt == TokenType.MOL_END or steps >= row_steps[j]:
                        done[j] = True
                cur = nxt

            smiles_list = [decode_smiles(bb_tokens[j]) for j in bb_local]
            # A rollout without MOL_END was cut off by the decoder context, not malformed.
            complete = [bb_tokens[j][-1] == TokenType.MOL_END for j in bb_local]
            if self._abort_truncated:
                for j, c in zip(bb_local, complete):
                    if not c:
                        types[chunk_idx[j]] = "ABORTED"
                kept = [p for p, c in enumerate(complete) if c]
                bb_local = [bb_local[p] for p in kept]
                smiles_list = [smiles_list[p] for p in kept]
                complete = [True] * len(kept)
            reactant_lists = get_reactants_batch(
                smiles_list, fpindex=self._fpindex, topk=100, use_edit_distance=True,
                repair=complete if self._repair_smiles else None,
            )
            for local_pos, j in enumerate(bb_local):
                gi = chunk_idx[j]
                reactants = reactant_lists[local_pos]
                if reactants is None:
                    types[gi] = "ABORTED"
                    items[gi] = None
                else:
                    types[gi] = "BB"
                    items[gi] = reactants

        for j in range(B):
            gi = chunk_idx[j]
            if types[gi] is None:
                types[gi] = "END"
                items[gi] = None

    # -- per-state bookkeeping (copied from Sampler._evolve_singlestep) -------

    def _expand_state(
        self,
        sampler: Sampler,
        base_state: State,
        sampled_type: str,
        sampled_item,
        sampling_direction: str,
        finished_m: list,
        next_m: list,
    ) -> None:
        for i in range(sampler._factor):
            if sampling_direction == "td":
                if sampled_type == "END":
                    finished_m.append(base_state)

                elif sampled_type == "BB" or sampled_type == "RXN":
                    mol_or_rxn, idx, score = sampled_item[i]
                    new_state = copy.deepcopy(base_state)
                    new_state.stack.push_topdown(mol_or_rxn, idx)
                    new_state.scores.append(score)
                    next_m.append(new_state)

                else:
                    sampler._aborted.append(base_state)

            else:
                if sampled_type == "END":
                    finished_m.append(base_state)

                elif sampled_type == "BB":
                    reactant, mol_idx, score = sampled_item[i]
                    new_state = copy.deepcopy(base_state)
                    new_state.stack.push_mol(reactant, mol_idx)
                    new_state.scores.append(score)
                    next_m.append(new_state)

                elif sampled_type == "RXN":
                    if i >= len(sampled_item):
                        sampler._aborted.append(new_state)
                        continue
                    new_state = copy.deepcopy(base_state)
                    for j in range(i, len(sampled_item)):  # try until success
                        reaction, rxn_idx, score = sampled_item[j]
                        success = new_state.stack.push_rxn(reaction, rxn_idx, product_limit=PRODUCT_LIMIT)
                        if success:
                            filtered = False
                            if sampler._mols_to_filter is not None:
                                for m in new_state.stack.get_top():
                                    if max([m.sim(f) for f in sampler._mols_to_filter]) > sampler._filter_sim:
                                        filtered = True
                                        print(f"Product molecule {m.csmiles} filtered")
                                        break
                            if not filtered:
                                finished_m.append(new_state)
                                new_state.scores.append(score)
                                next_m.append(new_state)
                                break
                    else:
                        j += 1
                        sampler._aborted.append(new_state)
                    sampled_item = sampled_item[:i] + sampled_item[j:]  # remove failed RXNs

                else:
                    sampler._aborted.append(base_state)

    # -- output -----------------------------------------------------------------

    def get_dataframes(self):
        return [s.get_dataframe() for s in self.samplers]
