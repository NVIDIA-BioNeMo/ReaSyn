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

import copy
from collections.abc import Iterable
from functools import cached_property
from multiprocessing.synchronize import Lock
import pandas as pd
import torch
import numpy as np

from reasyn.chem.fpindex import FingerprintIndex
from reasyn.chem.matrix import ReactantReactionMatrix
from reasyn.chem.mol import FingerprintOption, Molecule
from reasyn.data.collate import apply_collate, collate_tokens
from reasyn.data.common import featurize_stack
from reasyn.chem.featurize import decode_smiles, TokenType
from reasyn.models.reasyn import ReaSyn
from reasyn.utils.sample_utils import PRODUCT_LIMIT, get_reactants, get_reactions, \
    TimeLimit, PredictResult, State, ProductInfo, get_sub_stacks


class Sampler:
    def __init__(
        self,
        fpindex: FingerprintIndex,
        rxn_matrix: ReactantReactionMatrix,
        mol: Molecule,
        model: ReaSyn,
        factor: int = 16,
        max_active_states: int = 256,
        exact_break: bool = True,
        mol_ebb: Molecule | None = None,
        mols_to_filter=None,
        filter_sim: float = 0.8
    ) -> None:
        super().__init__()
        self._fpindex = fpindex
        self._rxn_matrix = rxn_matrix

        self.model = model
        self.device = next(iter(self.model.parameters())).device
        
        self._mol = mol
        # smiles = mol.tokenize_csmiles()
        smiles = mol.tokenize_csmiles_isomeric()
        self._smiles = smiles[None].to(self.device)
        
        if mol_ebb is not None:
            assert self.model.use_ebb, 'Model is not trained using EBB!'
        self._mol_ebb = mol_ebb

        self._factor = factor
        self._max_active_states = max_active_states
        self.exact_break = exact_break
        self._mols_to_filter = mols_to_filter
        self._filter_sim = filter_sim
        
        # input filtering
        if self._mols_to_filter is not None and \
            max([self._mol.sim(f) for f in self._mols_to_filter] or [-1]) > self._filter_sim:
            print(f'Input molecule {self._mol.csmiles} filtered')
            quit()
        
        self._active: list[State] = [State()]
        self._finished: list[State] = []
        self._aborted: list[State] = []

    @cached_property
    def code(self) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.inference_mode():
            return self.model.encoder(self._smiles)
        
    def _sort_states(self) -> None:
        self._active.sort(key=lambda s: s.score, reverse=True)
        self._active = self._active[: self._max_active_states]
    
    def _add_finished_states(self, finished) -> None:
        # remove failed states and num_steps=0 (just BB) states
        finished = [state for state in finished if state.stack.get_top()] # and state.stack.count_reactions()]
        for state in finished:
            state.scores = [max([p.sim(self._mol, FingerprintOption.morgan_for_tanimoto_similarity())
                                for p in state.stack.get_top()])]
        self._finished += finished
        # remove duplicated states
        self._finished = list({state.stack.get_action_string(): state for state in self._finished}.values())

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

            if self.exact_break:
                max_sim = max([state.score for state in self._finished] or [-1])
                if max_sim == 1.0:
                    break

            self._finished.sort(key=lambda s: s.score, reverse=True)
            
            sampling_direction = 'bu' if i % 2 == 0 else 'td'
            
            if self._finished:
                finished = [state for state in self._finished if state.stack.count_reactions()] # at least one reaction
                if finished:
                    scores = np.array([state.score for state in finished])
                    if scores.sum() == 0:
                        scores = np.ones_like(scores)
                    scores /= scores.sum()
                    self._active = []
                    for _ in range(self._max_active_states):
                        stack_to_repredict = np.random.choice(finished, p=scores).stack
                        sub_stack = get_sub_stacks(stack=stack_to_repredict,
                                                    num_samples=1, topdown=sampling_direction == 'td')[0]
                        self._active.append(State(sub_stack))
                        
            for _ in range(max_evolve_steps):
                self._evolve_singlestep(gpu_lock=gpu_lock, time_limit=time_limit,
                                           sampling_direction=sampling_direction)
                if self.exact_break:
                    max_sim = max([state.score for state in self._finished] or [-1])
                    if max_sim == 1.0:
                        break
            self._finished.sort(key=lambda s: s.score, reverse=True)
            
    @torch.no_grad()
    def _predict(
        self,
        code: torch.Tensor | None,
        code_padding_mask: torch.Tensor | None,
        tokens: torch.Tensor,
        temperature_token: float = 0.1,
        use_edit_distance: bool = True,
    ):
        def _sample_token(tokens):
            token_logits = self.model.sample(
                code=code,
                code_padding_mask=code_padding_mask,
                tokens=tokens,
                token_padding_mask=None)
            token_sampled = torch.multinomial(
                torch.nn.functional.softmax(token_logits / temperature_token, dim=-1),
                num_samples=1,
            )
            return token_sampled, token_logits

        assert len(tokens.shape) == 1, 'no batch allowed'
        
        if len(tokens) > self.model.max_len:
            sampled_type = 'ABORTED'
            sampled_item = None
        else:
            tokens = tokens[None, :]
            token_sampled, token_logits = _sample_token(tokens)

        # latter condition for BU (TokenType.MOL_START is given at the start)
        if token_sampled == TokenType.MOL_START or tokens[:, -1] == TokenType.MOL_START:
            sampled_type = 'BB'
            token_sampled_bb = [token_sampled]
            while token_sampled != TokenType.MOL_END and tokens.shape[-1] < self.model.max_len - 2:
                tokens = torch.hstack([tokens, token_sampled])
                token_sampled, _ = _sample_token(tokens)
                token_sampled_bb.append(token_sampled)
            smiles = decode_smiles(token_sampled_bb)
            sampled_item = get_reactants(smiles, fpindex=self._fpindex, topk=100, use_edit_distance=use_edit_distance)
            if sampled_item is None:
                sampled_type = 'ABORTED'
        elif token_sampled >= TokenType.RXN_MIN:
            sampled_type = 'RXN'
            reaction_logits = token_logits[0, TokenType.RXN_MIN : TokenType.RXN_MAX + 1]    # (115,)
            sampled_item = get_reactions(reaction_logits, rxn_matrix=self._rxn_matrix)
        else:
            sampled_type = 'END'
            sampled_item = None
        
        return PredictResult(sampled_type, sampled_item)

    def _evolve_singlestep(
        self,
        gpu_lock: Lock | None = None,
        time_limit: TimeLimit | None = None,
        sampling_direction: str = 'bu',
    ) -> None:
        if len(self._active) == 0:
            return
        
        feat_list = [
            featurize_stack(
                state.stack,
                end_token=False,
                sampling_direction=sampling_direction,
                use_isomeric=True,
            )
            for state in self._active
        ]

        if gpu_lock is not None:
            gpu_lock.acquire()

        code, code_padding_mask = self.code

        finished: list[State] = []
        next: list[State] = []
        for feat, base_state in zip(feat_list, self._active):
            if time_limit is not None and time_limit.exceeded():
                break
            
            tokens = feat['tokens'].to(self.device)
            result = self._predict(
                code=code,
                code_padding_mask=code_padding_mask,
                tokens=tokens,
            )
            sampled_type, sampled_item = result.sampled_type, result.sampled_item
            
            for i in range(self._factor):
                if sampling_direction == 'td':
                    if sampled_type == 'END':
                        finished.append(base_state)
                    
                    elif sampled_type == 'BB' or sampled_type == 'RXN':
                        mol_or_rxn, idx, score = sampled_item[i]
                        new_state = copy.deepcopy(base_state)
                        new_state.stack.push_topdown(mol_or_rxn, idx)
                        new_state.scores.append(score)
                        next.append(new_state)
                    
                    else:
                        self._aborted.append(base_state)
                
                else:
                    if sampled_type == 'END':
                        finished.append(base_state)

                    elif sampled_type == 'BB':
                        reactant, mol_idx, score = sampled_item[i]
                        new_state = copy.deepcopy(base_state)
                        new_state.stack.push_mol(reactant, mol_idx)
                        new_state.scores.append(score)
                        next.append(new_state)

                    elif sampled_type == 'RXN':
                        if i >= len(sampled_item):
                            self._aborted.append(new_state)
                            continue
                        new_state = copy.deepcopy(base_state)
                        for j in range(i, len(sampled_item)):  # try until success
                            reaction, rxn_idx, score = sampled_item[j]
                            success = new_state.stack.push_rxn(reaction, rxn_idx, product_limit=PRODUCT_LIMIT)
                            if success:
                                # intermediate filtering
                                filtered = False
                                if self._mols_to_filter is not None:
                                    for m in new_state.stack.get_top():
                                        if max([m.sim(f) for f in self._mols_to_filter]) > self._filter_sim:
                                            filtered = True
                                            print(f'Product molecule {m.csmiles} filtered')
                                            break
                                if not filtered:
                                    finished.append(new_state)
                                    new_state.scores.append(score)
                                    next.append(new_state)
                                    break
                        else:
                            j += 1
                            self._aborted.append(new_state)
                        sampled_item = sampled_item[:i] + sampled_item[j:]  # remove failed RXNs

                    else:
                        self._aborted.append(base_state)

        del self._active
        self._active = next
        self._sort_states()
        
        if sampling_direction == 'td':
            [state.stack.final_seq_topdown(product_limit=PRODUCT_LIMIT) for state in finished]
        self._add_finished_states(finished)

        if gpu_lock is not None:
            gpu_lock.release()
        
    def get_products(self) -> Iterable[ProductInfo]:
        visited: set[Molecule] = set()
        for state in self._finished:
            for mol in state.stack.get_top():
                if mol in visited:
                    continue
                yield ProductInfo(mol, state.stack)
                visited.add(mol)
        yield from []
    
    def get_dataframe(self, num_calc_extra_metrics: int = 10) -> pd.DataFrame:
        rows: list[dict[str, str | float]] = []
        smiles_to_mol: dict[str, Molecule] = {}
        for product in self.get_products():
            rows.append(
                {
                    "target": self._mol.smiles,
                    "smiles": product.molecule.smiles,
                    "score": self._mol.sim(product.molecule, FingerprintOption.morgan_for_tanimoto_similarity()),
                    "synthesis": product.stack.get_action_string(),
                    "num_steps": product.stack.count_reactions()
                }
            )
            smiles_to_mol[product.molecule.smiles] = product.molecule
        rows.sort(key=lambda r: r["score"], reverse=True)
        for row in rows[:num_calc_extra_metrics]:
            mol = smiles_to_mol[str(row["smiles"])]
            row["scf_sim"] = self._mol.scaffold.tanimoto_similarity(
                mol.scaffold,
                fp_option=FingerprintOption.morgan_for_tanimoto_similarity(),
            )
            row["pharm2d_sim"] = self._mol.dice_similarity(mol, fp_option=FingerprintOption.gobbi_pharm2d())
            row["rdkit_sim"] = self._mol.tanimoto_similarity(mol, fp_option=FingerprintOption.rdkit())

        df = pd.DataFrame(rows)
        return df
