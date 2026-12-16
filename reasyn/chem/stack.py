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

"""Reaction-stack generation backed by dicts of candidate-index lists."""


from __future__ import annotations

import dataclasses
import itertools
import random
from collections.abc import Iterable
from typing import TypeAlias

import numpy as np

from .matrix import ReactantReactionMatrix
from .mol import Molecule
from .reaction import Reaction, ReactionContainer


_NumReactants: TypeAlias = int
_MolOrRxnIndex: TypeAlias = int
_TokenType: TypeAlias = tuple[_NumReactants, _MolOrRxnIndex]


class Stack:
    def __init__(self) -> None:
        super().__init__()
        self._mols: list[Molecule] = []
        self._rxns: list[Reaction | None] = []
        self._tokens: list[_TokenType] = []
        self._stack: list[set[Molecule]] = []
        self._seq_topdown = []
        
    @property
    def mols(self) -> tuple[Molecule, ...]:
        return tuple(self._mols)

    @property
    def rxns(self) -> tuple[Reaction | None, ...]:
        return tuple(self._rxns)

    @property
    def tokens(self) -> tuple[_TokenType, ...]:
        return tuple(self._tokens)

    def get_top(self) -> set[Molecule]:
        return self._stack[-1] if self._stack else set()
        
    def get_one_top(self) -> Molecule:
        return next(iter(self.get_top()))

    def get_second_top(self) -> set[Molecule]:
        return self._stack[-2]

    def get_third_top(self) -> set[Molecule]:
        return self._stack[-3]

    def _run_rxn(self, rxn: Reaction, product_limit: int | None = None) -> list[Molecule]:
        prods: list[Molecule] = []
        if rxn.num_reactants == 1:
            for r in self.get_top():
                prods += rxn([r])
        elif rxn.num_reactants == 2:
            for r1, r2 in itertools.product(self.get_top(), self.get_second_top()):
                if product_limit is not None and len(prods) >= product_limit:
                    break
                prods += rxn([r1, r2]) + rxn([r2, r1])
        elif rxn.num_reactants == 3:
            for r1, r2, r3 in itertools.product(self.get_top(), self.get_second_top(), self.get_third_top()):
                if product_limit is not None and len(prods) >= product_limit:
                    break
                prods += (
                    rxn([r1, r2, r3])
                    + rxn([r1, r3, r2])
                    + rxn([r2, r1, r3])
                    + rxn([r2, r3, r1])
                    + rxn([r3, r2, r1])
                    + rxn([r3, r1, r2])
                )
        return prods

    def push_mol(self, mol: Molecule, index: int) -> None:
        self._mols.append(mol)
        self._rxns.append(None)
        self._tokens.append((0, index))
        self._stack.append({mol})
        
    def push_rxn(self, rxn: Reaction, index: int, product_limit: int | None = None) -> bool:
        if len(self._stack) < rxn.num_reactants:
            return False
        
        prods = self._run_rxn(rxn, product_limit)
        if len(prods) == 0:
            return False
        if product_limit is not None:
            prods = prods[:product_limit]
        prod: Molecule = random.choice(prods)

        self._mols.append(prod)
        self._rxns.append(rxn)
        self._tokens.append((rxn.num_reactants, index))
        for _ in range(rxn.num_reactants):
            self._stack.pop()
        self._stack.append(set(prods))
        return True
    
    def push_topdown(self, mol_or_rxn: Molecule | Reaction, index: int) -> None:
        if isinstance(mol_or_rxn, Molecule):
            self._mols.insert(0, mol_or_rxn)
            self._rxns.insert(0, None)
            self._tokens.insert(0, (0, index))
        else:
            self._mols.insert(0, None)
            self._rxns.insert(0, mol_or_rxn)
            self._tokens.insert(0, (mol_or_rxn.num_reactants, index))
        self._seq_topdown.append((mol_or_rxn, index))
    
    def final_seq_topdown(self, product_limit: int | None = None) -> None:
        self._mols = []
        self._rxns = []
        self._tokens = []
        self._stack = []
        
        success = False
        for mol_or_rxn, index in self._seq_topdown[::-1]:
            if isinstance(mol_or_rxn, Molecule):
                self.push_mol(mol_or_rxn, index)
            else:
                success = self.push_rxn(mol_or_rxn, index, product_limit=product_limit)
                if not success:
                    break
        return success
    
    def __len__(self) -> int:
        return len(self._mols)

    def __getitem__(self, index: int) -> Molecule:
        return self._mols[index]

    def get_mol_idx_seq(self) -> list[int | None]:
        return [t[1] if t[0] == 0 else None for t in self.tokens]

    def get_rxn_idx_seq(self) -> list[int | None]:
        return [t[1] if t[0] > 0 else None for t in self.tokens]

    def count_reactions(self) -> int:
        cnt = 0
        for rxn in self._rxns:
            if rxn is not None:
                cnt += 1
        return cnt

    def get_action_string(self, delim: str = ";") -> str:
        tokens: list[str] = []
        for mol, (num_reactants, idx) in zip(self._mols, self._tokens):
            if num_reactants == 0:
                tokens.append(mol.smiles)
            else:
                tokens.append(f"R{idx}")
        return delim.join(tokens)

    def get_stack_depth(self) -> int:
        return len(self._stack)


@dataclasses.dataclass(slots=True)
class IndexedReactantReactionSpace:
    """Precomputed compatible building-block rows for each reaction role.

    ``candidate_indices[reaction_index][role_index]`` is a Python ``list`` of
    every compatible building-block row. Route generation samples these lists
    directly and never scans a full compatibility-matrix column.
    """

    reactants: tuple[Molecule, ...]
    reactions: ReactionContainer
    candidate_indices: dict[int, list[list[int]]]
    reaction_reactant_counts: list[int]
    seed_reaction_indices: list[int]

    @classmethod
    def from_matrix(
        cls,
        matrix: ReactantReactionMatrix,
        num_building_blocks: int | None = None,
    ) -> "IndexedReactantReactionSpace":
        """Build the one-time inverted index from a compatibility matrix."""

        size = len(matrix.reactants) if num_building_blocks is None else int(
            num_building_blocks
        )
        if not 0 < size <= len(matrix.reactants):
            raise ValueError(
                "num_building_blocks must be in "
                f"[1, {len(matrix.reactants)}], got {size}"
            )

        matrix_values = matrix.matrix[:size]
        candidate_indices: dict[int, list[list[int]]] = {}
        for reaction_index, reaction in enumerate(matrix.reactions):
            reaction_column = matrix_values[:, reaction_index]
            candidate_indices[reaction_index] = [
                np.flatnonzero(
                    np.bitwise_and(reaction_column, 1 << role_index)
                ).tolist()
                for role_index in range(reaction.num_reactants)
            ]

        # Match ReactantReactionMatrix's existing selection semantics exactly.
        # In particular, the main-branch implementation treats all non-unary
        # seed reactions as requiring the two low role bits.
        full_flags = np.asarray(
            [
                0b01 if reaction.num_reactants == 1 else 0b11
                for reaction in matrix.reactions
            ],
            dtype=np.uint8,
        )
        populated_flags = np.bitwise_or.reduce(matrix_values, axis=0)
        seed_reaction_indices = np.flatnonzero(
            full_flags == populated_flags
        ).tolist()
        reaction_reactant_counts = np.count_nonzero(
            matrix_values, axis=0
        ).astype(np.int64).tolist()

        return cls(
            reactants=matrix.reactants[:size],
            reactions=matrix.reactions,
            candidate_indices=candidate_indices,
            reaction_reactant_counts=reaction_reactant_counts,
            seed_reaction_indices=seed_reaction_indices,
        )

    @property
    def num_building_blocks(self) -> int:
        return len(self.reactants)

    @property
    def num_candidate_indices(self) -> int:
        return sum(
            len(candidates)
            for role_candidates in self.candidate_indices.values()
            for candidates in role_candidates
        )

    def candidates(self, reaction_index: int, role_index: int) -> list[int]:
        return self.candidate_indices[reaction_index][role_index]

    def sample_reactant_index(self, reaction_index: int, role_index: int) -> int:
        candidates = self.candidates(reaction_index, role_index)
        if not candidates:
            raise ValueError(
                f"Reaction {reaction_index} role {role_index} has no candidates"
            )
        return candidates[int(np.random.randint(len(candidates)))]


def create_init_stack(
    space: IndexedReactantReactionSpace,
    weighted_ratio: float = 0.0,
) -> Stack:
    """Create an initial stack without a compatibility-column scan."""

    stack = Stack()
    if not space.seed_reaction_indices:
        raise ValueError("Indexed reaction space has no seedable reactions")
    if weighted_ratio != 0.0:
        probability_weighted = np.asarray(
            [
                space.reaction_reactant_counts[reaction_index]
                for reaction_index in space.seed_reaction_indices
            ],
            dtype=np.float32,
        )
        probability_weighted /= probability_weighted.sum()
        probability_uniform = np.ones_like(probability_weighted) / len(
            probability_weighted
        )
        probability = (
            weighted_ratio * probability_weighted
            + (1 - weighted_ratio) * probability_uniform
        )
        rxn_index = int(
            np.random.choice(space.seed_reaction_indices, p=probability)
        )
    else:
        rxn_index = random.choice(space.seed_reaction_indices)

    reaction = space.reactions[rxn_index]
    if reaction.num_reactants == 1:
        reactant_index = space.sample_reactant_index(rxn_index, 0)
        stack.push_mol(
            space.reactants[reactant_index],
            reactant_index,
        )
    elif reaction.num_reactants == 2:
        first_index = space.sample_reactant_index(rxn_index, 0)
        second_index = space.sample_reactant_index(rxn_index, 1)
        if random.randint(0, 1) % 2 == 1:
            first_index, second_index = second_index, first_index
        for reactant_index in (first_index, second_index):
            stack.push_mol(
                space.reactants[reactant_index],
                reactant_index,
            )
    elif reaction.num_reactants == 3:
        reactant_indices = [
            space.sample_reactant_index(rxn_index, role_index)
            for role_index in range(3)
        ]
        for reactant_index in random.sample(reactant_indices, 3):
            stack.push_mol(
                space.reactants[reactant_index],
                reactant_index,
            )
    else:
        raise ValueError(
            f"Unsupported reaction arity: {reaction.num_reactants}"
        )

    stack.push_rxn(reaction, rxn_index, product_limit=4)
    return stack


def expand_stack(
    stack: Stack,
    space: IndexedReactantReactionSpace,
) -> tuple[Stack, bool]:
    """Expand a stack by sampling precomputed role candidate lists."""

    matches = space.reactions.match_reactions(random.choice(list(stack.get_top())))
    if not matches:
        return stack, False

    reaction_index = random.choice(list(matches.keys()))
    reaction = space.reactions[reaction_index]
    matched_role = matches[reaction_index][0]

    if reaction.num_reactants == 1:
        return stack, False
    if reaction.num_reactants == 2:
        missing_role = 1 if matched_role == 0 else 0
        if not space.candidates(reaction_index, missing_role):
            return stack, False
        reactant_index = space.sample_reactant_index(
            reaction_index, missing_role
        )
        stack.push_mol(
            space.reactants[reactant_index],
            reactant_index,
        )
    elif reaction.num_reactants == 3:
        missing_roles = [
            role_index for role_index in range(3) if role_index != matched_role
        ]
        if any(
            not space.candidates(reaction_index, role_index)
            for role_index in missing_roles
        ):
            return stack, False
        for role_index in random.sample(missing_roles, 2):
            reactant_index = space.sample_reactant_index(
                reaction_index, role_index
            )
            stack.push_mol(
                space.reactants[reactant_index],
                reactant_index,
            )
    else:
        raise ValueError(
            f"Unsupported reaction arity: {reaction.num_reactants}"
        )

    reaction_success = stack.push_rxn(reaction, reaction_index, product_limit=4)
    return stack, reaction_success


def create_stack_step_by_step(
    space: IndexedReactantReactionSpace,
    min_num_reactions: int = 1,
    max_num_reactions: int = 5,
    max_num_atoms: int = 80,
    init_stack_weighted_ratio: float = 0.0,
) -> Iterable[Stack]:
    """Generate a route using only the precomputed dict/list index."""

    stack = create_init_stack(
        space,
        weighted_ratio=init_stack_weighted_ratio,
    )
    if min_num_reactions == 1:
        yield stack
    for reaction_depth in range(1, max_num_reactions):
        stack, changed = expand_stack(stack, space)
        if changed:
            if reaction_depth >= min_num_reactions - 1:
                yield stack
        else:
            break
        if max(molecule.num_atoms for molecule in stack.get_top()) > max_num_atoms:
            break
