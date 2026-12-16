# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Levenshtein distance from one query string to every SMILES of an index, on the GPU.

Bit-parallel algorithm of Hyyro (2003), with Myers' (1999) block extension for queries longer than
64 characters -- the same algorithm rapidfuzz runs on the CPU -- written as plain torch ops, so it
needs no custom kernel (Triton 3.3 cannot target sm_103 / GB300). The library is sorted by length,
longest first, and stored column by column: step ``j`` updates the contiguous slice of strings that
still have a ``j``-th character. Strings whose length differs from the query by more than the cutoff
are skipped, since their distance exceeds it anyway.
"""

from collections.abc import Sequence

import numpy as np
import torch


class GpuLevenshtein:
    def __init__(self, smiles: Sequence[str], device: torch.device, cutoff: int) -> None:
        lens = np.fromiter((len(s) for s in smiles), dtype=np.int64, count=len(smiles))
        order = np.argsort(-lens, kind="stable")
        self._lens = lens[order]
        blob = np.frombuffer("".join(smiles[i] for i in order).encode("ascii"), dtype=np.uint8)
        offsets = np.zeros(len(smiles), dtype=np.int64)
        np.cumsum(self._lens[:-1], out=offsets[1:])
        max_len = int(self._lens[0]) if len(smiles) else 0
        # _n_longer[j]: number of strings with more than j characters (a prefix of the order).
        self._n_longer = np.searchsorted(-self._lens, -np.arange(max_len), side="left")
        self._cols = [torch.from_numpy(blob[offsets[:n] + j]).to(device) for j, n in enumerate(self._n_longer)]
        self._order = torch.from_numpy(order).to(device)
        self._lens_t = torch.from_numpy(self._lens).to(device)
        self._device = device
        self._cutoff = cutoff

    @torch.no_grad()
    def distances(self, query: str) -> torch.Tensor:
        """(N,) int32 distances in the index's original order; anything above the cutoff comes back
        as ``cutoff + 1``, like rapidfuzz's ``Levenshtein.distance(..., score_cutoff=cutoff)``."""
        m, c, dev = len(query), self._cutoff, self._device
        # Strings with length in [m - c, m + c] form the window [a, b) of the length order.
        a = int(np.searchsorted(-self._lens, -(m + c), side="left"))
        b = int(np.searchsorted(-self._lens, -(m - c), side="right"))
        full = torch.full((len(self._lens),), c + 1, dtype=torch.int32, device=dev)
        if a >= b:
            return full
        if m == 0:
            full[self._order[a:b]] = self._lens_t[a:b].to(torch.int32)
            return full

        n_words = (m + 63) // 64
        peq = np.zeros((n_words, 256), dtype=np.uint64)
        for i, ch in enumerate(query.encode("ascii")):
            peq[i // 64, ch] |= np.uint64(1) << np.uint64(i % 64)
        peq = torch.from_numpy(peq.view(np.int64)).to(dev)
        last = 1 << ((m - 1) % 64)
        if last >= 1 << 63:
            last -= 1 << 64  # same bit pattern as a signed int64

        width = b - a
        vp = torch.full((n_words, width), -1, dtype=torch.int64, device=dev)
        vn = torch.zeros((n_words, width), dtype=torch.int64, device=dev)
        dist = torch.full((width,), m, dtype=torch.int32, device=dev)
        for j in range(min(len(self._cols), m + c)):
            n = min(b, int(self._n_longer[j])) - a
            if n <= 0:
                break
            ch = self._cols[j][a:a + n].long()
            hp_carry, hn_carry = 1, 0
            for w in range(n_words):
                x = peq[w][ch] | hn_carry
                v, u = vp[w, :n], vn[w, :n]
                d0 = (((x & v) + v) ^ v) | x | u
                hp = u | ~(d0 | v)
                hn = d0 & v
                if w < n_words - 1:
                    hp_next, hn_next = (hp >> 63) & 1, (hn >> 63) & 1
                else:
                    hp_next, hn_next = (hp & last).ne(0), (hn & last).ne(0)
                hp = (hp << 1) | hp_carry
                hn = (hn << 1) | hn_carry
                vp[w, :n] = hn | ~(d0 | hp)
                vn[w, :n] = hp & d0
                hp_carry, hn_carry = hp_next, hn_next
            dist[:n] += hp_carry.to(torch.int32) - hn_carry.to(torch.int32)
        full[self._order[a:b]] = dist.clamp_(max=c + 1)
        return full
