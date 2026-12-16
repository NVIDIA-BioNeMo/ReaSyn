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

import torch
from torch import nn

from reasyn.models.packed_encoder import PackedCausalTransformerEncoder
from reasyn.models.positional_encoding import PositionalEncoding


class Decoder(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        num_layers: int = 6,
        pe_max_len: int = 32,
        enc_pe_max_len: int = 32,
        output_norm: bool = False,
        vocab_size: int = 272,
    ) -> None:
        super().__init__()
        self.in_token = nn.Embedding(vocab_size, d_model)
        self.enc_pe_max_len = enc_pe_max_len
        self.pe_dec = PositionalEncoding(d_model=d_model, max_len=pe_max_len + enc_pe_max_len)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            norm_first=True,
        )
        encoder_norm = nn.LayerNorm(d_model) if output_norm else None
        # Pack non-pad tokens so causal SDPA can use FlashAttention without a
        # dense key-padding mask, while remaining equivalent to masked attention.
        self.dec = PackedCausalTransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers,
            norm=encoder_norm,
        )

    def forward(
        self,
        code: torch.Tensor | None,
        code_padding_mask: torch.Tensor,
        tokens: torch.Tensor,
        token_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # during sampling
        code = torch.hstack([code, torch.zeros(code.shape[0],
                                                self.enc_pe_max_len - code.shape[1],
                                                code.shape[2], device=code.device)])
        
        x = self.in_token(tokens)
        x = torch.hstack([code, x])
        x = self.pe_dec(x)
        
        code_padding_mask = torch.hstack([code_padding_mask, torch.full((code_padding_mask.shape[0],
                                                                        self.enc_pe_max_len - code_padding_mask.shape[1]),
                                                                        True, device=code_padding_mask.device)])
        
        if token_padding_mask is None:
            token_padding_mask = torch.full((tokens.shape[0], tokens.shape[1]), False, device=x.device)
        token_padding_mask = torch.hstack([code_padding_mask, token_padding_mask])

        y = self.dec(src=x, src_key_padding_mask=token_padding_mask)
        return y
