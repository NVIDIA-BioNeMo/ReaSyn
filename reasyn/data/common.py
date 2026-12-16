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

from collections.abc import Sequence
import random
import torch
from reasyn.chem.mol import Molecule
from reasyn.chem.stack import Stack
from reasyn.chem.featurize import TokenType


def featurize_stack_actions(
    mol_seq,
    rxn_idx_seq,
    end_token: bool,
    sampling_direction='bu',
    sampling=False,
    use_isomeric=False
) -> dict[str, torch.Tensor]:
    # smiles_mask_rev:  (True) START & END & PAD & RXN, (False) MOL
    
    # remove product molecule (the last one in mol_seq) during training
    if not sampling:
        # mol_seq is list or tuple
        mol_seq = mol_seq[:-1] + type(mol_seq)([None])
    
    direction = 'BU'
    if (not sampling and random.random() > 0.5) or \
        (sampling and sampling_direction == 'td'):
        # During training: randomly choose BU / TD
        # During sampling: designate sampling direction
        direction = 'TD'
        mol_seq, rxn_idx_seq = mol_seq[::-1], rxn_idx_seq[::-1]
    
    seq = [TokenType.START]
    if direction == 'BU':
        seq.append(TokenType.BU)
    else:
        seq.append(TokenType.TD)
    
    smiles_mask_rev = [1] * len(seq)
    
    for mol, rxn_idx in zip(mol_seq, rxn_idx_seq):
        if rxn_idx is not None: # RXN
            seq.append(rxn_idx + TokenType.RXN_MIN) # 0~114 -> 157~271
            smiles_mask_rev.append(1)
            
        elif mol is not None:   # BB
            if use_isomeric:
                smiles = mol.tokenize_csmiles_isomeric()
            else:
                smiles = mol.tokenize_csmiles()
            seq.append(TokenType.MOL_START)
            seq.extend(smiles + TokenType.MOL_END)  # 1~153 -> 4~156
            seq.append(TokenType.MOL_END)
            smiles_mask_rev.extend([0] * (2 + len(smiles)))
            
    if end_token:
        seq.append(0)
        smiles_mask_rev.append(1)
        
    seq = torch.tensor(seq, dtype=torch.long)
    smiles_mask_rev = torch.tensor(smiles_mask_rev, dtype=torch.bool)
    token_padding_mask = torch.zeros_like(seq).to(torch.bool)
    
    feats = {
        'tokens': seq,
        'smiles_mask_rev': smiles_mask_rev,
        'token_padding_mask': token_padding_mask
    }
    return feats


def featurize_stack(
    stack: Stack,
    end_token: bool,
    sampling_direction: str = 'bu',
    use_isomeric: bool = False,
) -> dict[str, torch.Tensor]:
    return featurize_stack_actions(
            mol_seq=stack._mols,
            rxn_idx_seq=stack.get_rxn_idx_seq(),
            end_token=end_token,
            sampling_direction=sampling_direction,
            sampling=True,
            use_isomeric=use_isomeric
        )


def create_data(
    product: Molecule,
    mol_seq: Sequence[Molecule],
    rxn_idx_seq: Sequence[int | None],
    use_isomeric: bool = False,
):
    stack_feats = featurize_stack_actions(
        rxn_idx_seq=rxn_idx_seq,
        mol_seq=mol_seq,
        end_token=True,
        use_isomeric=use_isomeric
    )
    if use_isomeric:
        smiles = product.tokenize_csmiles_isomeric()
    else:
        smiles = product.tokenize_csmiles()
    data = {
        "smiles": smiles,
        "tokens": stack_feats["tokens"],
        "smiles_mask_rev": stack_feats["smiles_mask_rev"],
        "token_padding_mask": stack_feats["token_padding_mask"]
    }
    return data
