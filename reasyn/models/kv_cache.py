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

"""Incremental (KV-cached, CUDA-graphed) inference path for the ReaSyn decoder.

Sampling calls the decoder once per generated token, but ``ReaSyn.sample`` only ever
uses ``h[:, -1]``. The stock ``nn.TransformerDecoder`` re-projects and re-attends the
entire prefix through all 10 layers on every step and throws the rest away. Two things
are exploited here:

* The mask is causal, so position ``i``'s output cannot depend on anything after it.
  Caching K/V and advancing one token at a time is the same arithmetic, not an
  approximation. Cross-attention K/V depend only on the encoder ``code``, which is
  fixed for a whole molecule, so they are projected once per molecule.
* At batch size 1 a step is ~250 tiny kernels, and CPU-side dispatch (tens of
  microseconds per op here) dwarfs the GPU work. So the decode runs from captured CUDA
  graphs: one launch instead of ~250.

Two graphs are captured once, at construction:

``_step_graph``    advances the cache by a single token -- the inner loop of building-
                   block SMILES decoding, and the bulk of all calls.
``_prefill_graph`` absorbs up to ``CHUNK`` tokens at once -- the initial prefix of each
                   prediction, and cache misses when the sampler jumps to an unrelated
                   state. Short prefixes are padded to ``CHUNK`` rather than given their
                   own capture. The padding writes junk K/V past the real end of the
                   prefix, which is harmless: a later step at position ``p`` rewrites
                   slot ``p`` before attending, and never looks beyond it.

Everything the graphs touch lives in preallocated buffers -- token, position, K/V caches
and cross-attention K/V -- so a single pair of captures serves every molecule and every
sequence length. The eager path remains for the tail of very long sequences and for any
call the caches cannot serve.

The decoder has no cross-attention. It zero-pads the encoder output ``code`` to
``E = enc_pe_max_len`` rows, puts it in front of the token embeddings, adds ``pe_dec`` over the
combined sequence, and runs a causal stack of ``nn.TransformerEncoderLayer`` layers with the pad
rows packed out. Two things follow:

* The code rows come before every token, so under the causal mask their per-layer K/V depend
  only on the target molecule. They are computed once per molecule by a causal pass over the
  code rows, except that it
  takes the whole layer stack rather than one projection -- and then sit in the same
  self-attention cache as the tokens.
* Token ``i`` takes its positional encoding from absolute position ``E + i`` however many code
  rows are real, and attends to every real code row plus tokens ``0 .. i``.

``IncrementalDecoder`` lays its cache out exactly like the model's sequence: slot ``j`` is
absolute position ``j``, code in ``[0, E)`` with pad rows masked off, tokens from ``E`` on.
``BatchedIncrementalDecoder`` instead puts code in ``[0, Scap)`` so the cache only spans
the longest target in the batch.
"""

import copy

import torch
import torch.nn.functional as F

from .packed_encoder import PackedCausalTransformerEncoder


# Prefixes handed to the prefill graph top out around 50 tokens in practice, so 64
# absorbs every one of them in a single replay. Going wider only pads more.
CHUNK = 64

# Decoding one token is a chain of GEMVs, so what is left after the attention rewrite is
# bound by how many bytes of weights get read. Inference runs off a reduced-precision
# copy; the model's fp32 parameters are untouched and logits come back as fp32.
DTYPE = torch.bfloat16


def _check_decoder(decoder) -> None:
    dec = decoder.dec
    if not isinstance(dec, PackedCausalTransformerEncoder):
        raise TypeError("KV cache requires the causal PackedCausalTransformerEncoder decoder")
    for layer in dec.layers:
        if not layer.norm_first:
            raise ValueError("KV cache assumes norm_first=True layers")


class IncrementalDecoder:
    """Mirrors the ``Decoder`` (causal ``nn.TransformerEncoderLayer`` stack, norm_first)
    + token head, in eval mode, for a single sequence."""

    def __init__(self, model, use_cuda_graph: bool = True, dtype: torch.dtype = DTYPE) -> None:
        decoder = model.decoder
        _check_decoder(decoder)
        dec = decoder.dec

        # A private reduced-precision copy of everything the decode touches, so the model's
        # own fp32 parameters (and any training use of them) are unaffected.
        self._device = dec.layers[0].self_attn.in_proj_weight.device
        self._dtype = dtype
        cast = lambda m: copy.deepcopy(m).to(device=self._device, dtype=dtype).eval()
        self._layers = [cast(layer) for layer in dec.layers]
        self._out_norm = cast(dec.norm) if dec.norm is not None else None
        self._token_head = cast(model.token_head)
        self._in_token = cast(decoder.in_token)
        self._pe = decoder.pe_dec.pe.to(device=self._device, dtype=dtype)  # (1, E + max_len, d)

        attn = self._layers[0].self_attn
        self.nhead = attn.num_heads
        self.d_model = attn.embed_dim
        self.head_dim = self.d_model // self.nhead
        self.enc_len = decoder.enc_pe_max_len  # E
        self.total = self._pe.size(1)  # cache slots, E + max_len
        self.max_len = self.total - self.enc_len  # token capacity
        self.chunk = min(CHUNK, self.max_len)

        self._alloc_state()
        self._invalidate_code()

        self._step_graph = self._prefill_graph = None
        if use_cuda_graph and self._device.type == "cuda":
            self._capture_all()

    # -- buffers ----------------------------------------------------------------

    def _alloc_state(self) -> None:
        n, T, H, D = len(self._layers), self.total, self.nhead, self.head_dim
        kw = {"device": self._device, "dtype": self._dtype}
        dev = self._device
        self._k = torch.zeros(n, 1, H, T, D, **kw)
        self._v = torch.zeros(n, 1, H, T, D, **kw)
        # Additive 0 / -inf mask with one row per token position, folded into the scores by
        # baddbmm. Token columns are causal; the code columns are rewritten per molecule to
        # drop pad rows, and start fully masked since no molecule is loaded yet.
        rows = torch.arange(self.max_len, device=dev)
        cols = torch.arange(T, device=dev)
        self._self_bias = torch.where(
            cols[None, :] <= self.enc_len + rows[:, None], 0.0, float("-inf")
        ).to(**kw)
        self._self_bias[:, : self.enc_len] = float("-inf")

        self._tok = torch.zeros(1, 1, dtype=torch.long, device=dev)
        self._pos = torch.zeros(1, dtype=torch.long, device=dev)
        self._ptok = torch.zeros(1, self.chunk, dtype=torch.long, device=dev)
        self._pstart = torch.zeros(1, dtype=torch.long, device=dev)
        self._plast = torch.zeros(1, dtype=torch.long, device=dev)
        self._arange = torch.arange(self.max_len, device=dev)
        self._arange_chunk = torch.arange(self.chunk, device=dev)

    # -- cache state ------------------------------------------------------------

    def _invalidate_code(self) -> None:
        self._code = None
        self._tokens = None  # CPU int64 (cached_len,), the token prefix currently in _k/_v

    def reset(self) -> None:
        self._invalidate_code()

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(1, n, d_model) -> (1, nhead, n, head_dim)"""
        return x.unflatten(-1, (self.nhead, self.head_dim)).transpose(1, 2)

    def _build_prefix_kv(self, code: torch.Tensor, code_padding_mask: torch.Tensor | None) -> None:
        """Run the code rows through the layer stack -- causal, pad keys dropped, as the packed
        decoder does -- and leave each layer's K/V in cache slots ``[0, S)``."""
        S = code.size(1)
        E = self.enc_len
        if S > E:
            raise ValueError(f"encoder output of length {S} exceeds capacity {E}")
        self._code = code
        dev = self._device
        if code_padding_mask is None:
            # The decoder then keeps every one of its E rows, zero padding included.
            code = F.pad(code, (0, 0, 0, E - S))
            S = E
            valid = torch.ones(S, dtype=torch.bool, device=dev)
        else:
            valid = ~code_padding_mask[0]
        r = torch.arange(S, device=dev)
        allowed = (r[None, :] <= r[:, None]) & valid[None, :]
        bias = torch.where(allowed, 0.0, float("-inf")).to(self._dtype)[None]  # (1, S, S)

        x = code.to(self._dtype) + self._pe[:, :S]
        last = len(self._layers) - 1
        for i, layer in enumerate(self._layers):
            attn = layer.self_attn
            qkv = F.linear(layer.norm1(x), attn.in_proj_weight, attn.in_proj_bias)
            q, k, v = (self._split_heads(t) for t in qkv.chunk(3, dim=-1))
            self._k[i, :, :, :S] = k
            self._v[i, :, :, :S] = v
            if i == last:
                break  # only the K/V are kept; the last layer's output is never read
            x = x + attn.out_proj(self._attend(q, k, v, bias))
            x = x + layer.linear2(layer.activation(layer.linear1(layer.norm2(x))))

        code_valid = torch.zeros(E, dtype=torch.bool, device=dev)
        code_valid[:S] = valid
        # Pad slots stay masked off; zero (rather than stale) K/V keeps 0 * value finite.
        self._k[:, :, :, :E].masked_fill_(~code_valid[:, None], 0)
        self._v[:, :, :, :E].masked_fill_(~code_valid[:, None], 0)
        self._self_bias[:, :E] = torch.where(code_valid, 0.0, float("-inf")).to(self._dtype)

    # -- the shared layer stack -------------------------------------------------

    def _attend(self, q, k, v, bias) -> torch.Tensor:
        """Attention as three batched GEMMs, returning (1, n, d_model).

        SDPA's fused kernels are built for long queries and cost time proportional to
        the cache length -- 53us over a 512-entry cache here, against ~16us for this
        chain, which is flat in the cache length because a one-token step reduces to a
        matrix-vector product. With ten layers and two attentions each that was most of
        the step. ``bias`` is an additive 0 / -inf mask folded into the scores by
        ``baddbmm``, which also saves materialising a boolean mask.
        """
        H, D = self.nhead, self.head_dim
        n = q.size(2)
        scores = torch.baddbmm(
            bias, q.reshape(H, n, D), k.squeeze(0).transpose(1, 2), alpha=D**-0.5
        )
        a = torch.bmm(torch.softmax(scores, dim=-1), v.squeeze(0))  # (H, n, D)
        # For n == 1 the head-major result is already the concatenated layout.
        return a.reshape(1, 1, H * D) if n == 1 else a.transpose(0, 1).reshape(1, n, H * D)

    def _layer_stack(self, x, k, v, bias, pick) -> torch.Tensor:
        """``k``/``v`` are callables that deposit this layer's new entries in the cache and
        return the keys/values to attend over; ``pick`` selects the output row."""
        for i, layer in enumerate(self._layers):
            attn = layer.self_attn
            qkv = F.linear(layer.norm1(x), attn.in_proj_weight, attn.in_proj_bias)
            q, nk, nv = (self._split_heads(t) for t in qkv.chunk(3, dim=-1))
            x = x + attn.out_proj(self._attend(q, k(i, nk), v(i, nv), bias))
            x = x + layer.linear2(layer.activation(layer.linear1(layer.norm2(x))))

        if self._out_norm is not None:
            x = self._out_norm(x)
        # Back to fp32 inside the capture, so callers (softmax, multinomial, the numpy path in
        # get_reactions) never see a reduced-precision tensor.
        return self._token_head(pick(x)).float()

    def _scatter(self, buf, slots):
        def put(i, new):
            buf[i].index_copy_(2, slots, new)
            return buf[i]

        return put

    # -- graph bodies -----------------------------------------------------------

    def _step_body(self) -> torch.Tensor:
        slot = self._pos + self.enc_len
        x = self._in_token(self._tok) + self._pe.index_select(1, slot)
        return self._layer_stack(
            x,
            self._scatter(self._k, slot),
            self._scatter(self._v, slot),
            self._self_bias.index_select(0, self._pos)[None],
            lambda h: h[:, -1],
        )

    def _prefill_body(self) -> torch.Tensor:
        positions = self._pstart + self._arange_chunk  # token positions, (chunk,)
        slots = positions + self.enc_len
        x = self._in_token(self._ptok) + self._pe.index_select(1, slots)
        return self._layer_stack(
            x,
            self._scatter(self._k, slots),
            self._scatter(self._v, slots),
            self._self_bias.index_select(0, positions)[None],
            lambda h: h.index_select(1, self._plast)[:, 0],
        )

    def _capture_all(self) -> None:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._step_body()
                self._prefill_body()
        torch.cuda.current_stream().wait_stream(stream)

        self._step_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._step_graph):
            self._step_logits = self._step_body()
        self._prefill_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._prefill_graph):
            self._prefill_logits = self._prefill_body()

        # Warmup and capture scribbled over the caches; nothing is live yet.
        self._k.zero_()
        self._v.zero_()

    # -- eager fallback ---------------------------------------------------------

    def _run_eager(self, tokens: torch.Tensor, start: int) -> torch.Tensor:
        """Advance the cache over ``tokens`` (1, n) at token positions ``start .. start + n``."""
        n = tokens.size(1)
        positions = self._arange[start : start + n]
        slots = positions + self.enc_len
        x = self._in_token(tokens) + self._pe.index_select(1, slots)
        return self._layer_stack(
            x,
            self._scatter(self._k, slots),
            self._scatter(self._v, slots),
            self._self_bias.index_select(0, positions)[None],
            lambda h: h[:, -1],
        )

    # -- entry point ------------------------------------------------------------

    def logits(
        self,
        code: torch.Tensor,
        code_padding_mask: torch.Tensor | None,
        tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Token logits for the final position of ``tokens`` (1, seqlen). Shape (1, vocab)."""
        if code is not self._code:
            self._invalidate_code()
            self._build_prefix_kv(code, code_padding_mask)

        seqlen = tokens.size(1)
        tokens_cpu = tokens[0].to("cpu")

        # Reuse the longest token prefix already in the cache. The final position always has
        # to be recomputed -- its hidden state is not retained -- hence the seqlen - 1.
        keep = 0
        if self._tokens is not None:
            limit = min(self._tokens.numel(), seqlen - 1)
            if limit > 0:
                nz = (self._tokens[:limit] != tokens_cpu[:limit]).nonzero()
                keep = limit if nz.numel() == 0 else int(nz[0])
        self._tokens = tokens_cpu

        out = None
        while keep < seqlen:
            n = seqlen - keep
            if self._step_graph is not None and n == 1:
                self._tok.copy_(tokens[:, keep:])
                self._pos.fill_(keep)
                self._step_graph.replay()
                out = self._step_logits.clone()
            elif self._prefill_graph is not None and keep + self.chunk <= self.max_len:
                n = min(n, self.chunk)
                self._ptok[:, :n].copy_(tokens[:, keep : keep + n])
                self._ptok[:, n:] = 0
                self._pstart.fill_(keep)
                self._plast.fill_(n - 1)
                self._prefill_graph.replay()
                out = self._prefill_logits.clone()
            else:
                out = self._run_eager(tokens[:, keep:], keep)
                n = seqlen - keep
            keep += n
        return out


# Batch-size granularity for the captured step graphs. The actual batch of active states is
# padded up to the next multiple of this, so a handful of graphs cover every step; padded rows
# cost GPU work (one launch, regardless) but never CPU-side launch overhead.
GRAPH_BUCKET = 128


class BatchedIncrementalDecoder:
    """Batched, CUDA-graphed, KV-cached decoder for ``B > 1`` active states.

    Each row's cache holds its target's
    code K/V in slots ``[0, Scap)`` (pad rows masked per row) followed by its tokens: token
    ``i`` at slot ``Scap + i`` with the positional encoding of ``E + i``. Keeping code and
    tokens in one buffer lets every layer run a single attention over it.

    Producing code K/V takes a full causal pass through the layer stack, so
    :meth:`set_targets` runs it once per target molecule and :meth:`set_batch` only copies each
    row's molecule in -- many rows share a molecule.

    Usage: :meth:`set_targets` once per group of target molecules, then per decode batch
    :meth:`configure` (cheap no-op once warm) -> :meth:`set_batch` -> :meth:`prefill` ->
    repeated :meth:`step`.
    """

    def __init__(self, model, use_cuda_graph: bool = True, dtype: torch.dtype = DTYPE) -> None:
        decoder = model.decoder
        _check_decoder(decoder)
        dec = decoder.dec

        self.device = dec.layers[0].self_attn.in_proj_weight.device
        self.dtype = dtype
        cast = lambda m: copy.deepcopy(m).to(device=self.device, dtype=dtype).eval()
        self.layers = [cast(layer) for layer in dec.layers]
        self.out_norm = cast(dec.norm) if dec.norm is not None else None
        self.token_head = cast(model.token_head)
        self.in_token = cast(decoder.in_token)
        self.pe = decoder.pe_dec.pe.to(device=self.device, dtype=dtype)  # (1, E + max_len, d)

        attn = self.layers[0].self_attn
        self.H = attn.num_heads
        self.d_model = attn.embed_dim
        self.D = self.d_model // self.H
        self.enc_len = decoder.enc_pe_max_len  # E
        self.max_len = self.pe.size(1) - self.enc_len

        self._Bcap = self._Lcap = self._Scap = 0
        self._configured = False
        self._allow_graph = use_cuda_graph
        self._use_graph = False
        self._graphs: dict[int, tuple] = {}
        self.B = 0
        self._tgt_k = self._tgt_v = self._tgt_valid = None

    # -- helpers ----------------------------------------------------------------

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        """(B, L, d) -> (B, H, L, D)"""
        return x.unflatten(-1, (self.H, self.D)).transpose(1, 2)

    def _merge(self, x: torch.Tensor) -> torch.Tensor:
        """(B, H, L, D) -> (B, L, d)"""
        return x.transpose(1, 2).reshape(x.size(0), x.size(2), self.d_model)

    def _ff(self, layer, x: torch.Tensor) -> torch.Tensor:
        return layer.linear2(layer.activation(layer.linear1(layer.norm2(x))))

    def _buckets(self) -> list[int]:
        g = GRAPH_BUCKET
        bs = [min((k + 1) * g, self._Bcap) for k in range((self._Bcap + g - 1) // g)]
        return sorted(set(bs))

    def _bucket(self, B: int) -> int:
        for b in self._buckets():
            if b >= B:
                return b
        return self._Bcap

    # -- setup ------------------------------------------------------------------

    @torch.no_grad()
    def set_targets(self, code: torch.Tensor, code_padding_mask: torch.Tensor | None) -> None:
        """Run every target's code rows ``code`` (M, S, d) through the layer stack once and keep
        the per-layer K/V, (n_layers, M, H, S, D), for :meth:`set_batch` to copy from."""
        M, S, _ = code.shape
        if S > self.enc_len:
            raise ValueError(f"encoder output of length {S} exceeds capacity {self.enc_len}")
        dev = self.device
        if code_padding_mask is None:
            # The decoder then keeps every one of its E rows, zero padding included.
            code = F.pad(code, (0, 0, 0, self.enc_len - S))
            S = self.enc_len
            valid = torch.ones(M, S, dtype=torch.bool, device=dev)
        else:
            valid = ~code_padding_mask
        r = torch.arange(S, device=dev)
        allowed = (r[None, :] <= r[:, None])[None] & valid[:, None, :]  # (M, S, S)
        mask = torch.zeros(M, 1, S, S, dtype=self.dtype, device=dev).masked_fill_(
            ~allowed[:, None], float("-inf")
        )

        n = len(self.layers)
        self._tgt_k = torch.empty(n, M, self.H, S, self.D, dtype=self.dtype, device=dev)
        self._tgt_v = torch.empty_like(self._tgt_k)
        x = code.to(self.dtype) + self.pe[:, :S]
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            qkv = F.linear(layer.norm1(x), attn.in_proj_weight, attn.in_proj_bias)
            q, k, v = (self._split(t) for t in qkv.chunk(3, dim=-1))
            self._tgt_k[i] = k
            self._tgt_v[i] = v
            if i == n - 1:
                break  # only the K/V are kept; the last layer's output is never read
            x = x + attn.out_proj(self._merge(F.scaled_dot_product_attention(q, k, v, attn_mask=mask)))
            x = x + self._ff(layer, x)
        # Pad rows stay masked off; zero (rather than whatever the pass left) keeps 0 * value finite.
        pad = ~valid[None, :, None, :, None]
        self._tgt_k.masked_fill_(pad, 0)
        self._tgt_v.masked_fill_(pad, 0)
        self._tgt_valid = valid

    def configure(self, Bcap: int, Lcap: int, Scap: int) -> None:
        """Ensure fixed buffers (and captured step graphs) cover at least these dimensions.

        Cheap no-op when already large enough; grows (reallocate + recapture) otherwise. The
        buffers are shared across every micro-batch this decoder serves, so this settles after
        the first few chunks."""
        Lcap = min(Lcap, self.max_len)
        if self._configured and Bcap <= self._Bcap and Lcap <= self._Lcap and Scap <= self._Scap:
            return
        self._Bcap = max(Bcap, self._Bcap)
        self._Lcap = max(Lcap, self._Lcap)
        self._Scap = max(Scap, self._Scap)
        self._alloc()
        self._graphs = {}
        self._use_graph = self._allow_graph and self.device.type == "cuda"
        if self._use_graph:
            try:
                self._capture_all()
            except Exception as e:  # never let graph capture break correctness
                print(f"[batched-kv] CUDA graph capture failed ({e}); falling back to eager step")
                self._use_graph = False
                self._graphs = {}
        self._configured = True

    def _alloc(self) -> None:
        n = len(self.layers)
        kw = {"device": self.device, "dtype": self.dtype}
        B, T, H, D = self._Bcap, self._Scap + self._Lcap, self.H, self.D
        self.kv_k = torch.zeros(n, B, H, T, D, **kw)
        self.kv_v = torch.zeros(n, B, H, T, D, **kw)
        # Code columns [0, Scap) are set per decode batch by set_batch, token columns per step.
        self._self_bias = torch.zeros(B, 1, 1, T, **kw)
        self._tok = torch.zeros(B, 1, dtype=torch.long, device=self.device)
        self._pos = torch.zeros(B, dtype=torch.long, device=self.device)
        self._pos_idx = torch.zeros(B, H, 1, D, dtype=torch.long, device=self.device)
        self.cursor = torch.zeros(B, dtype=torch.long, device=self.device)
        self._arange_L = torch.arange(self._Lcap, device=self.device)

    def _capture_all(self) -> None:
        # Safe dummy state (no all -inf rows, valid indices) so warmup/capture never NaNs.
        for t in (self.kv_k, self.kv_v, self._self_bias):
            t.zero_()
        self._tok.zero_(); self._pos.zero_(); self._pos_idx.zero_()
        for b in self._buckets():
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._step_body(b)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                logits = self._step_body(b)
            self._graphs[b] = (graph, logits)
        self.kv_k.zero_()
        self.kv_v.zero_()

    def set_batch(self, mol_ids: torch.Tensor) -> None:
        """Load rows 0..B-1 with the code K/V of target ``mol_ids`` (B,), indices into the
        ``code`` given to :meth:`set_targets`, and mask each row's pad code slots."""
        B = mol_ids.numel()
        S, Scap = self._tgt_k.size(3), self._Scap
        self.B = B
        self.kv_k[:, :B, :, :S] = self._tgt_k[:, mol_ids]
        self.kv_v[:, :B, :, :S] = self._tgt_v[:, mol_ids]
        if S < Scap:
            self.kv_k[:, :B, :, S:Scap] = 0
            self.kv_v[:, :B, :, S:Scap] = 0
        code_valid = torch.zeros(B, Scap, dtype=torch.bool, device=self.device)
        code_valid[:, :S] = self._tgt_valid[mol_ids]
        # Padded rows (>= B) keep whatever finite bias they had; their output is ignored.
        self._self_bias[:B, 0, 0, :Scap] = torch.where(code_valid, 0.0, float("-inf")).to(self.dtype)
        self.cursor[:B].zero_()

    # -- decode -----------------------------------------------------------------

    def _step_body(self, n: int) -> torch.Tensor:
        """One-token decode for the first ``n`` rows off the fixed buffers; returns (n, vocab)
        fp32 logits. Used both for graph capture and as the eager fallback."""
        pos = self._pos[:n]
        x = self.in_token(self._tok[:n]) + self.pe[0].index_select(0, pos + self.enc_len)[:, None, :]
        bias = self._self_bias[:n]
        pos_idx = self._pos_idx[:n]

        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            qkv = F.linear(layer.norm1(x), attn.in_proj_weight, attn.in_proj_bias)
            q, k, v = (self._split(t) for t in qkv.chunk(3, dim=-1))  # (n, H, 1, D)
            self.kv_k[i][:n].scatter_(2, pos_idx, k)
            self.kv_v[i][:n].scatter_(2, pos_idx, v)
            a = self._merge(
                F.scaled_dot_product_attention(q, self.kv_k[i][:n], self.kv_v[i][:n], attn_mask=bias)
            )
            x = x + attn.out_proj(a)
            x = x + self._ff(layer, x)

        if self.out_norm is not None:
            x = self.out_norm(x)
        return self.token_head(x[:, 0]).float()

    @torch.no_grad()
    def prefill(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Absorb right-padded token prefixes ``tokens`` (B, Lp) into rows 0..B-1 after their
        code; return logits at each row's last real token (``lengths - 1``), shape (B, vocab)
        fp32. Sets ``cursor = lengths``. Eager (variable prefix length)."""
        B, Lp = tokens.shape
        dev = self.device
        Scap = self._Scap
        x = self.in_token(tokens) + self.pe[:, self.enc_len : self.enc_len + Lp]  # (B, Lp, d)

        ar = torch.arange(Lp, device=dev)
        causal = ar[None, :] <= ar[:, None]                 # (Lp, Lp) allowed
        key_valid = ar[None, :] < lengths[:, None]          # (B, Lp)
        allowed = causal[None] & key_valid[:, None, :]      # (B, Lp, Lp)
        tok_mask = torch.zeros(B, 1, Lp, Lp, dtype=self.dtype, device=dev).masked_fill_(
            ~allowed[:, None], float("-inf")
        )
        code_mask = self._self_bias[:B, :, :, :Scap].expand(B, 1, Lp, Scap)
        mask = torch.cat([code_mask, tok_mask], dim=-1)     # (B, 1, Lp, Scap + Lp)

        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            qkv = F.linear(layer.norm1(x), attn.in_proj_weight, attn.in_proj_bias)
            q, k, v = (self._split(t) for t in qkv.chunk(3, dim=-1))
            self.kv_k[i][:B, :, Scap : Scap + Lp] = k
            self.kv_v[i][:B, :, Scap : Scap + Lp] = v
            a = self._merge(
                F.scaled_dot_product_attention(
                    q,
                    self.kv_k[i][:B, :, : Scap + Lp],
                    self.kv_v[i][:B, :, : Scap + Lp],
                    attn_mask=mask,
                )
            )
            x = x + attn.out_proj(a)
            x = x + self._ff(layer, x)

        if self.out_norm is not None:
            x = self.out_norm(x)
        self.cursor[:B] = lengths
        last = x[torch.arange(B, device=dev), lengths - 1]  # (B, d)
        return self.token_head(last).float()

    @torch.no_grad()
    def step(self, tokens: torch.Tensor) -> torch.Tensor:
        """Advance the first ``B = tokens.numel()`` rows by one token, writing it at each row's
        ``cursor`` and returning next-token logits (B, vocab) fp32. Advances ``cursor``."""
        B = tokens.size(0)
        n = self._bucket(B) if self._use_graph else B

        self._tok[:B, 0] = tokens
        self._pos[:B] = self.cursor[:B].clamp(max=self._Lcap - 1)
        if n > B:  # zero the padded rows so their (ignored) compute stays well-defined
            self._tok[B:n].zero_()
            self._pos[B:n].zero_()
        slot = self._pos[:n] + self._Scap
        self._pos_idx[:n].copy_(slot.view(n, 1, 1, 1).expand(n, self.H, 1, self.D))
        tok_bias = self._self_bias[:n, :, :, self._Scap :]
        tok_bias.zero_()
        future = self._arange_L[None, :] > self._pos[:n, None]  # (n, Lcap)
        tok_bias.masked_fill_(future[:, None, None, :], float("-inf"))

        if self._use_graph:
            graph, logits = self._graphs[n]
            graph.replay()
            out = logits[:B].clone()
        else:
            out = self._step_body(B).clone()

        self.cursor[:B] = self.cursor[:B] + 1
        return out
