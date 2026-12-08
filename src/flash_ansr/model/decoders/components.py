"""Decoder-specific building blocks, including attention and positional encodings."""
from typing import Optional, Tuple, cast

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from flash_ansr.model.common import FeedForward, get_norm_layer
from flash_ansr.model.common.components import QKNorm


class RotaryEmbedding(nn.Module):
    """Rotary positional embeddings (RoPE) cache."""

    def __init__(
        self,
        dim: int,
        max_seq_len: int = 4096,
        base: int = 10000,
    ):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq)

        device = inv_freq.device
        t = torch.arange(self.max_seq_len, device=device)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, x: torch.Tensor, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the cached ``(cos, sin)`` rotary tables truncated to ``seq_len``, cast to ``x``'s dtype.

        Raises
        ------
        ValueError
            If ``seq_len`` exceeds the configured ``max_seq_len``.
        """
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}")
        cos_cached = self.cos_cached
        sin_cached = self.sin_cached
        if not isinstance(cos_cached, torch.Tensor) or not isinstance(sin_cached, torch.Tensor):
            raise RuntimeError("RotaryEmbedding buffers not initialised as tensors")
        return (
            cos_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
            sin_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
        )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the last dimension by half: return ``cat(-x2, x1)`` where ``x1``/``x2`` are its two halves."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary positional embeddings to the query and key tensors using the given ``cos``/``sin`` tables.

    Parameters
    ----------
    xq : torch.Tensor
        Query tensor to rotate.
    xk : torch.Tensor
        Key tensor to rotate.
    cos : torch.Tensor
        Cosine component of the rotary table, broadcastable to ``xq``/``xk``.
    sin : torch.Tensor
        Sine component of the rotary table, broadcastable to ``xq``/``xk``.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        The rotated query and key tensors, each cast back to its input dtype.
    """
    xq_out = (xq * cos) + (rotate_half(xq) * sin)
    xk_out = (xk * cos) + (rotate_half(xk) * sin)
    return xq_out.type_as(xq), xk_out.type_as(xk)


class Attention(nn.Module):
    """Multi-head attention layer with optional rotary embeddings."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        dropout: float = 0.0,
        use_rope: bool = False,
        use_xsa: bool = False,
        use_gate: bool = False,
        use_qk_norm: bool = False,
    ):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")

        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.use_rope = use_rope
        self.use_xsa = use_xsa

        self.w_q = nn.Linear(dim, dim)
        self.w_k = nn.Linear(dim, dim)
        self.w_v = nn.Linear(dim, dim)
        self.w_o = nn.Linear(dim, dim)
        self.dropout = dropout
        # Gated attention (Qiu et al. 2025, arXiv:2505.06708): an elementwise, head-specific sigmoid gate on
        # the attention output, computed from the query stream, before the output projection. A head can then
        # return ~0 by closing its gate instead of parking its softmax mass on a token that says nothing: the
        # attention sink that T8-120M builds at position 0 (4 % of the self-attention mass in layer 0, 45 %
        # in layer 9) together with massive activations in ~5 residual channels (300-740x the median),
        # measured on its training stream 2026-11-03. Off by default: checkpoints without it load unchanged.
        self.use_gate = use_gate
        self.w_g: nn.Linear | None = nn.Linear(dim, dim) if use_gate else None
        # QK-norm (owner 2026-12-05): per-head RMS norm of queries and keys before RoPE; off by default.
        self.use_qk_norm = use_qk_norm
        self.q_norm: QKNorm | None = QKNorm(self.head_dim) if use_qk_norm else None
        self.k_norm: QKNorm | None = QKNorm(self.head_dim) if use_qk_norm else None

    def _norm_q(self, q: torch.Tensor) -> torch.Tensor:
        return q if self.q_norm is None else self.q_norm(q)

    def _norm_k(self, k: torch.Tensor) -> torch.Tensor:
        return k if self.k_norm is None else self.k_norm(k)

    def _gated(self, attn_output: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        """``attn_output`` (batch, len_q, dim), heads concatenated, times the query's gate when enabled."""
        if self.w_g is None:
            return attn_output
        return attn_output * torch.sigmoid(self.w_g(query))

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor | None,
        rope_emb: Tuple[torch.Tensor, torch.Tensor],
        is_causal: bool = False,
        past_key_value: Tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """``attn_mask`` (boolean, True = attend, broadcastable to ``(B, H, L, S)``) replaces the
        ``is_causal`` flag when given: the prefix decoder's data block attends bidirectionally while
        the expression tokens stay causal, a pattern the flag cannot express."""
        batch_size_q, seq_len_q, _ = query.shape

        q = self.w_q(query)
        q = self._norm_q(q.view(batch_size_q, seq_len_q, self.n_heads, self.head_dim).transpose(1, 2))

        if key_value is not None:
            batch_size_kv, seq_len_kv, _ = key_value.shape
            k = self.w_k(key_value)
            v = self.w_v(key_value)
            k = self._norm_k(k.view(batch_size_kv, seq_len_kv, self.n_heads, self.head_dim).transpose(1, 2))
            v = v.view(batch_size_kv, seq_len_kv, self.n_heads, self.head_dim).transpose(1, 2)

            if self.use_rope:
                cos, sin = rope_emb
                q, k = apply_rotary_emb(q, k, cos, sin)

            if past_key_value is not None:
                # Self-attention incremental: append new K/V to cached
                k = torch.cat([past_key_value[0], k], dim=2)
                v = torch.cat([past_key_value[1], v], dim=2)
        elif past_key_value is not None:
            # Static KV from cache (cross-attention reuse): skip K/V computation
            k, v = past_key_value
            if self.use_rope:
                cos, sin = rope_emb
                q = (q * cos) + (rotate_half(q) * sin)
                q = q.type_as(query)
        else:
            raise ValueError("Either key_value or past_key_value must be provided")

        # Ensure K/V batch dim matches Q (handles encoder memory broadcast).
        #
        # The EXPAND is a correctness requirement, not an optimization (#52): cross-attention
        # decodes `draws` rows against a single encoder memory, so K/V arrive with batch 1, and
        # SDPA's contract pairs (N, ..., Hq, L, E) with (N, ..., H, S, E) -- the SAME N. Leaving
        # the batch dim to broadcast is outside that contract and backends disagree: correct on
        # CPU/CUDA, silently wrong on MPS once head_dim >= 64. Never drop the expand.
        #
        # The `.contiguous()` on top is a genuine trade-off, and the two sides were measured under
        # different objectives. #58 made the STATIC path (:250) a stride-0 view for MEMORY: that
        # path caches the expanded K/V for the whole chunk, so materializing costs 671 MB per layer
        # (13.4 GB over 20) held for the life of the decode. This path expands per call, so the
        # copy is transient -- and dropping it here measured SLOWER on both decode paths (sampling
        # c=256 5.63 -> 5.72 s, beam w=32 1.39 -> 1.42 s, min of 3, CPU / 4 threads, 2026-08-26),
        # because SDPA takes a faster kernel on contiguous storage than on a broadcast view.
        # CPU wall-clock at modest shapes; the memory side is NOT measured here, and at GPU shapes
        # (draws=512) the footprint argument may well win. Re-measure both before changing.
        if k.shape[0] != batch_size_q:
            k = k.expand(batch_size_q, -1, -1, -1).contiguous()
            v = v.expand(batch_size_q, -1, -1, -1).contiguous()

        attn_output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            is_causal=(is_causal and attn_mask is None) if past_key_value is None else False,
            dropout_p=self.dropout if self.training else 0.0,
        )

        if self.use_xsa:
            # Exclusive Self-Attention (Zhai 2026, arXiv:2603.09078): subtract from each
            # token's attention output the component parallel to that token's OWN value
            # vector. Self-attention only. The query positions' own values are the LAST
            # seq_len_q slots of v -- correct for both full-sequence forward (seq_len_kv ==
            # seq_len_q) and cached decode (v = cat([past_v, new_v]); the fresh new_v are
            # exactly the current query positions' values). Using cached v here would
            # subtract the wrong vector -- the documented KV-cache correctness bug.
            own_v = v[:, :, -seq_len_q:, :]
            dot = (attn_output * own_v).sum(dim=-1, keepdim=True)
            denom = (own_v * own_v).sum(dim=-1, keepdim=True) + 1e-12
            attn_output = attn_output - (dot / denom) * own_v

        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size_q, seq_len_q, -1)
        output = self.w_o(self._gated(attn_output, query))

        if use_cache:
            return output, (k, v)
        return output

    # --- Static-shape (graph-capturable) decode path (additive; the dynamic path above is unchanged) ---

    def forward_static_self(
        self,
        query: torch.Tensor,
        rope_emb: Tuple[torch.Tensor, torch.Tensor],
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        position: int,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Position-indexed self-attention for a single new token (seq_len_q == 1). Writes the new
        K/V into the preallocated buffers at ``position`` (replacing the dynamic ``torch.cat`` grow),
        then reads the FULL buffer under ``attn_mask`` (slots > position masked). XSA is supported here:
        the current token's own value is the freshly-computed ``v`` (seq_len_q==1), which is exactly the
        dynamic path's ``v[:, :, -seq_len_q:, :]`` -- so the orthogonalization is bit-identical to dynamic."""
        batch_size_q, seq_len_q, _ = query.shape
        q = self._norm_q(self.w_q(query).view(batch_size_q, seq_len_q, self.n_heads, self.head_dim).transpose(1, 2))
        k = self._norm_k(self.w_k(query).view(batch_size_q, seq_len_q, self.n_heads, self.head_dim).transpose(1, 2))
        v = self.w_v(query).view(batch_size_q, seq_len_q, self.n_heads, self.head_dim).transpose(1, 2)
        if self.use_rope:
            cos, sin = rope_emb
            q, k = apply_rotary_emb(q, k, cos, sin)
        k_buf[:, :, position, :] = k[:, :, 0, :]
        v_buf[:, :, position, :] = v[:, :, 0, :]
        attn_output = F.scaled_dot_product_attention(q, k_buf, v_buf, attn_mask=attn_mask)
        if self.use_xsa:
            # Exclusive Self-Attention: subtract the component of the attention output parallel to THIS
            # token's own value. `own_v` is the freshly-computed value for the single new token (NOT the
            # cached buffer) -- identical to the dynamic path's `v[:, :, -seq_len_q:, :]`, so bit-identical.
            own_v = v
            dot = (attn_output * own_v).sum(dim=-1, keepdim=True)
            denom = (own_v * own_v).sum(dim=-1, keepdim=True) + 1e-12
            attn_output = attn_output - (dot / denom) * own_v
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size_q, seq_len_q, -1)
        return self.w_o(self._gated(attn_output, query))

    def forward_static_cross(
        self,
        query: torch.Tensor,
        encoder_memory: torch.Tensor,
        ca_holder: list,
    ) -> torch.Tensor:
        """Cross-attention against the STATIC encoder memory: K/V are computed once and cached in
        ``ca_holder`` (a 1-element list), reused every decode step. Cross-attn uses no RoPE."""
        if self.use_rope:
            raise NotImplementedError("static cross-attention with RoPE is not supported (cross-attn is RoPE-free)")
        batch_size_q, seq_len_q, _ = query.shape
        cached = ca_holder[0]
        if cached is None:
            bk, sk, _ = encoder_memory.shape
            k = self._norm_k(self.w_k(encoder_memory).view(bk, sk, self.n_heads, self.head_dim).transpose(1, 2))
            v = self.w_v(encoder_memory).view(bk, sk, self.n_heads, self.head_dim).transpose(1, 2)
            cached = (k, v)
            ca_holder[0] = cached
        k, v = cached
        q = self._norm_q(self.w_q(query).view(batch_size_q, seq_len_q, self.n_heads, self.head_dim).transpose(1, 2))
        # Ensure K/V batch dim matches Q (handles encoder memory broadcast); a stride-0 view, so
        # satisfying the shape contract costs no copy. Cached so the expand runs once per decode.
        if k.shape[0] != batch_size_q:
            k = k.expand(batch_size_q, -1, -1, -1)
            v = v.expand(batch_size_q, -1, -1, -1)
            ca_holder[0] = (k, v)
        attn_output = F.scaled_dot_product_attention(q, k, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size_q, seq_len_q, -1)
        return self.w_o(self._gated(attn_output, query))


class TransformerDecoderBlock(nn.Module):
    """Transformer decoder block with optional RoPE, checkpointing, and pre/post-norm."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        ffn_hidden_dim: Optional[int] = None,
        dropout: float = 0.0,
        use_checkpointing: bool = False,
        use_rope_self_attn: bool = False,
        use_rope_cross_attn: bool = False,
        use_xsa_self_attn: bool = False,
        gate_self_attn: bool = False,
        gate_cross_attn: bool = False,
        qk_norm_self_attn: bool = False,
        qk_norm_cross_attn: bool = False,
        self_attn_norm_type: str = "rms",
        cross_attn_norm_type: str = "rms",
        ffn_norm_type: str = "rms",
        norm_position: str = "pre",
        use_cross_attention: bool = True,
    ):
        super().__init__()
        self.use_checkpointing = use_checkpointing
        # The prefix decoder (v26) reads the data from its own sequence: no cross-attention
        # sublayer at all, the block is self-attention + FFN.
        self.use_cross_attention = bool(use_cross_attention)

        norm_position_l = norm_position.lower()
        if norm_position_l not in ("pre", "post"):
            raise ValueError(f"norm_position must be 'pre' or 'post', got {norm_position!r}")
        self.norm_position = norm_position_l

        self.self_attn_norm = get_norm_layer(self_attn_norm_type, dim)
        # XSA is applied to the decoder's causal SELF-attention only; cross-attention has
        # no "own value" (values come from the encoder memory) so it is left untouched.
        self.self_attention = Attention(dim=dim, n_heads=n_heads, dropout=dropout, use_rope=use_rope_self_attn, use_xsa=use_xsa_self_attn,
                                        use_gate=gate_self_attn, use_qk_norm=qk_norm_self_attn)

        self.cross_attn_norm: nn.Module | None = None
        self.cross_attention: Attention | None = None
        if self.use_cross_attention:
            self.cross_attn_norm = get_norm_layer(cross_attn_norm_type, dim)
            self.cross_attention = Attention(dim=dim, n_heads=n_heads, dropout=dropout, use_rope=use_rope_cross_attn,
                                             use_gate=gate_cross_attn, use_qk_norm=qk_norm_cross_attn)

        self.ffn_norm = get_norm_layer(ffn_norm_type, dim)
        self.ffn = FeedForward(dim=dim, hidden_dim=ffn_hidden_dim, dropout=dropout)

    def _forward(
        self,
        x: torch.Tensor,
        encoder_memory: torch.Tensor,
        rope_emb: Tuple[torch.Tensor, torch.Tensor],
        past_key_value: Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | Tuple[torch.Tensor, Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]]:
        sa_past = past_key_value[0] if past_key_value is not None else None
        ca_past = past_key_value[1] if past_key_value is not None else None

        if self.norm_position == "pre":
            normed_x = self.self_attn_norm(x)
            sa_out = self.self_attention(normed_x, normed_x, rope_emb=rope_emb, is_causal=True, past_key_value=sa_past, use_cache=use_cache, attn_mask=attn_mask)
            if use_cache:
                sa_out, sa_cache = sa_out
            x = x + sa_out

            if self.use_cross_attention:
                assert self.cross_attention is not None and self.cross_attn_norm is not None
                # When cross-attention cache is available, pass key_value=None to reuse cached K/V
                ca_key_value = None if ca_past is not None else encoder_memory
                ca_out = self.cross_attention(self.cross_attn_norm(x), ca_key_value, rope_emb=rope_emb, past_key_value=ca_past, use_cache=use_cache)
                if use_cache:
                    ca_out, ca_cache = ca_out
                x = x + ca_out
            elif use_cache:
                ca_cache = self._empty_cross_cache(x)

            x = x + self.ffn(self.ffn_norm(x))
        else:
            # Post-norm: x = norm(x + sublayer(x))
            sa_out = self.self_attention(x, x, rope_emb=rope_emb, is_causal=True, past_key_value=sa_past, use_cache=use_cache, attn_mask=attn_mask)
            if use_cache:
                sa_out, sa_cache = sa_out
            x = self.self_attn_norm(x + sa_out)

            if self.use_cross_attention:
                assert self.cross_attention is not None and self.cross_attn_norm is not None
                ca_key_value = None if ca_past is not None else encoder_memory
                ca_out = self.cross_attention(x, ca_key_value, rope_emb=rope_emb, past_key_value=ca_past, use_cache=use_cache)
                if use_cache:
                    ca_out, ca_cache = ca_out
                x = self.cross_attn_norm(x + ca_out)
            elif use_cache:
                ca_cache = self._empty_cross_cache(x)

            x = self.ffn_norm(x + self.ffn(x))

        if use_cache:
            return x, (sa_cache, ca_cache)
        return x

    def _empty_cross_cache(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """A zero-length cross-attention K/V pair. A block without cross-attention still returns the
        per-layer cache in the ``((sa_k, sa_v), (ca_k, ca_v))`` shape every decode loop indexes, so
        the loops gather, concatenate and seed the static cache without a special case; a
        zero-length pair costs nothing and is never read."""
        empty = x.new_zeros(x.shape[0], self.self_attention.n_heads, 0, self.self_attention.head_dim)
        return empty, empty

    def forward(
        self,
        x: torch.Tensor,
        encoder_memory: torch.Tensor,
        rope_emb: Tuple[torch.Tensor, torch.Tensor],
        past_key_value: Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | Tuple[torch.Tensor, Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]]:
        if self.training and self.use_checkpointing:
            cos, sin = rope_emb

            def ckpt_fn(
                x: torch.Tensor,
                encoder_memory: torch.Tensor,
                cos: torch.Tensor,
                sin: torch.Tensor,
            ) -> torch.Tensor:
                # _forward returns a bare Tensor when use_cache is unset (the ckpt path never caches).
                return cast(torch.Tensor, self._forward(x, encoder_memory, (cos, sin), attn_mask=attn_mask))

            return checkpoint(ckpt_fn, x, encoder_memory, cos, sin, use_reentrant=False)

        return self._forward(x, encoder_memory, rope_emb, past_key_value=past_key_value, use_cache=use_cache, attn_mask=attn_mask)

    def forward_static(
        self,
        x: torch.Tensor,
        encoder_memory: torch.Tensor,
        rope_emb: Tuple[torch.Tensor, torch.Tensor],
        sa_buf: Tuple[torch.Tensor, torch.Tensor],
        ca_holder: list,
        position: int,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Pre-norm static decode step (pre-norm, RoPE-self only; XSA supported;
        the caller capability-gates the rest). Mirrors the pre-norm branch of ``_forward`` but with
        position-indexed in-place KV writes instead of the dynamic cat-grow + active-row gather."""
        if self.norm_position != "pre":
            raise NotImplementedError("static decode supports pre-norm only")
        normed_x = self.self_attn_norm(x)
        sa_out = self.self_attention.forward_static_self(normed_x, rope_emb, sa_buf[0], sa_buf[1], position, attn_mask)
        x = x + sa_out
        if self.use_cross_attention:
            assert self.cross_attention is not None and self.cross_attn_norm is not None
            ca_out = self.cross_attention.forward_static_cross(self.cross_attn_norm(x), encoder_memory, ca_holder)
            x = x + ca_out
        x = x + self.ffn(self.ffn_norm(x))
        return x


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding utility for experiments and ablations."""

    def __init__(self) -> None:
        super().__init__()
        self.seq_len: int | None = None
        self.input_size: int | None = None
        self.encoding: torch.Tensor | None = None

    def forward(
        self,
        x: torch.Tensor | None = None,
        shape: tuple[int, int] | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        if shape is not None and device is not None:
            T, E = shape
        elif x is not None:
            if len(x.shape) < 3:
                x = x.unsqueeze(0)
            _, T, E = x.shape
            device = x.device
        else:
            raise ValueError("Either X or shape and device must be provided")

        E_compat = E + E % 2

        current_encoding = self.encoding
        current_device = current_encoding.device if current_encoding is not None else None

        if self.seq_len is None or (
            T,
            E_compat,
            device,
        ) != (
            self.seq_len,
            self.input_size,
            current_device,
        ):
            self.seq_len = T
            self.input_size = E_compat
            self.encoding = torch.zeros((T, E_compat), device=device)

            t = 1 / 10000 ** (torch.arange(0, E_compat, 2) / E_compat)
            k = torch.arange(T, device=device)
            v = torch.outer(k, t)

            self.encoding[:, 0::2] = v.sin()
            self.encoding[:, 1::2] = v.cos()

        if self.encoding is None:
            raise RuntimeError("Positional encoding buffer not initialised")

        return self.encoding[:, :E]
