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
import torch.nn as nn

from .encoder import Encoder
from .decoder import Decoder
from .classifier_head import ClassifierHead
from reasyn.chem.featurize import TokenType


_DECODE_DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}


class ReaSyn(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.use_ebb = False
        self.encoder = Encoder(**cfg.encoder)
        
        self.d_model: int = cfg.decoder.d_model
        self.max_len = cfg.decoder.pe_max_len
        self.vocab_size = int(max(TokenType)) + 1
        self.decoder = Decoder(**cfg.decoder, enc_pe_max_len=cfg.encoder.pe_max_len,
                               vocab_size=self.vocab_size)
        self.token_head = ClassifierHead(self.d_model, self.vocab_size)
        self.set_decode_options()

    def set_decode_options(
        self,
        use_kv_cache: bool = True,
        use_cuda_graph: bool = True,
        decode_dtype: str = "bf16",
    ) -> None:
        """Select the sampling decode path.

        ``use_cuda_graph`` and ``decode_dtype`` only apply to the KV-cache decoders. With
        ``use_kv_cache=False`` every step reruns the full ``[code, tokens]`` sequence through the
        model's own fp32 decoder, i.e. the original decode path.
        """
        self.use_kv_cache = use_kv_cache
        self.use_cuda_graph = use_cuda_graph
        self.decode_dtype = _DECODE_DTYPES[decode_dtype]
        # Both are built lazily from the options above, so drop any built under old ones.
        self._kv_cache = None
        self._batched_inc = None

    def forward(
        self,
        smiles: torch.Tensor,
        tokens: torch.Tensor,
        token_padding_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        code, code_padding_mask = self.encoder(smiles=smiles)
        
        h = self.decoder(
            code=code,
            code_padding_mask=code_padding_mask,
            tokens=tokens,
            token_padding_mask=token_padding_mask,
        )
        logits = self.token_head(h)
        return logits
    
    def sample(
        self,
        code: torch.Tensor | None,
        code_padding_mask: torch.Tensor | None,
        tokens: torch.Tensor,
        token_padding_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        # The code prefix precedes every token under the causal mask, so its per-layer K/V are
        # fixed for a molecule and a KV cache reproduces this exactly.
        if self._can_use_kv_cache(code, tokens, token_padding_mask):
            return self._kv_cache.logits(code, code_padding_mask, tokens)
        h = self.decoder(
            code=code,
            code_padding_mask=code_padding_mask,
            tokens=tokens,
            token_padding_mask=token_padding_mask,
        )
        h = h[:, -1]    # (1, h_dim)
        logits = self.token_head(h)
        return logits

    def sample_batch(
        self,
        code: torch.Tensor,
        code_padding_mask: torch.Tensor | None,
        tokens: torch.Tensor,
        token_padding_mask: torch.Tensor | None,
        last_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Batched eager decode for B > 1 active states.

        ``tokens`` is a right-padded ``(B, L)`` batch, ``last_idx`` is the ``(B,)`` index of
        each row's final real token, and ``code`` / ``code_padding_mask`` are already gathered
        per row. Returns next-token logits at each row's last real token, shape ``(B, vocab)``
        in fp32. The decoder output is ``[code padded to enc_pe_max_len, tokens]``, hence the
        offset.

        This runs the plain (KV-cache-free) fp32 decoder over the full sequence; the batched
        sampler uses it when the KV cache is disabled.
        """
        h = self.decoder(
            code=code,
            code_padding_mask=code_padding_mask,
            tokens=tokens,
            token_padding_mask=token_padding_mask,
        )  # (B, enc_pe_max_len + L, d_model)
        rows = torch.arange(h.size(0), device=h.device)
        h_last = h[rows, self.decoder.enc_pe_max_len + last_idx]  # (B, d_model)
        return self.token_head(h_last).float()

    def _can_use_kv_cache(self, code, tokens, token_padding_mask) -> bool:
        if (
            not self.use_kv_cache
            or code is None
            or token_padding_mask is not None
            or tokens.size(0) != 1
            or self.training
        ):
            return False
        if self._kv_cache is None:
            from .kv_cache import IncrementalDecoder
            self._kv_cache = IncrementalDecoder(
                self, use_cuda_graph=self.use_cuda_graph, dtype=self.decode_dtype
            )
        return True
