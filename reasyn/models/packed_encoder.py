# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Causal Transformer encoder that keeps FlashAttention while masking pads.

Right-padded real tokens stay in order after packing, so causal attention on the
packed sequence matches dense causal attention plus a key padding mask. Packing
avoids a dense ``attn_mask``, which would disable the SDPA flash kernel.
"""

from __future__ import annotations

import copy

import torch
from torch import nn


def _pack(hidden: torch.Tensor, keep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = keep.sum(dim=1)
    max_len = int(lengths.max().item())
    packed_keep = torch.arange(max_len, device=hidden.device)[None, :] < lengths[:, None]
    packed = hidden.new_zeros(hidden.shape[0], max_len, hidden.shape[-1])
    packed[packed_keep] = hidden[keep]
    return packed, packed_keep


def packed_causal_encoder_layer_forward(
    layer: nn.TransformerEncoderLayer,
    src: torch.Tensor,
    keep: torch.Tensor,
) -> torch.Tensor:
    x = src
    normed = layer.norm1(x)
    packed, packed_keep = _pack(normed, keep)
    causal_mask = nn.Transformer.generate_square_subsequent_mask(
        sz=packed.size(1),
        dtype=packed.dtype,
        device=packed.device,
    )
    attn_packed, _ = layer.self_attn(
        packed,
        packed,
        packed,
        attn_mask=causal_mask,
        need_weights=False,
        is_causal=True,
    )
    attn_full = torch.zeros(x.shape, dtype=attn_packed.dtype, device=x.device)
    attn_full[keep] = attn_packed[packed_keep]
    x = x + layer.dropout1(attn_full.to(dtype=x.dtype))
    x = x + layer._ff_block(layer.norm2(x))
    return x


class PackedCausalTransformerEncoder(nn.Module):
    def __init__(
        self,
        encoder_layer: nn.TransformerEncoderLayer,
        num_layers: int,
        norm: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [copy.deepcopy(encoder_layer) for _ in range(num_layers)]
        )
        self.norm = norm

    def forward(self, src: torch.Tensor, src_key_padding_mask: torch.Tensor) -> torch.Tensor:
        if src_key_padding_mask.dtype != torch.bool:
            raise TypeError("src_key_padding_mask must be a bool tensor (True = pad)")
        keep = ~src_key_padding_mask
        if not torch.all(keep.any(dim=1)):
            raise ValueError("Each sequence must contain at least one non-pad token")
        x = src
        for layer in self.layers:
            x = packed_causal_encoder_layer_forward(layer, x, keep)
        if self.norm is not None:
            x = self.norm(x)
        return x
