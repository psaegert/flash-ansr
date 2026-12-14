"""Decoder-specific building blocks, including attention and positional encodings."""
from typing import Optional, Tuple, cast

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from flash_ansr.model.common import FeedForward, RMSNorm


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
    ):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")

        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.use_rope = use_rope

        self.w_q = nn.Linear(dim, dim)
        # A key bias b adds the same q . b to every logit of a query, which softmax cancels (its gradient is zero in
        # exact arithmetic), unless rotary embeddings rotate it by position. So only rotated keys carry one;
        # cross-attention reads the encoder memory, whose positions are only seed indices, and is not rotated.
        self.w_k = nn.Linear(dim, dim, bias=use_rope)
        self.w_v = nn.Linear(dim, dim)
        self.w_o = nn.Linear(dim, dim)
        self.dropout = dropout

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor | None,
        rope_emb: Tuple[torch.Tensor, torch.Tensor],
        is_causal: bool = False,
        past_key_value: Tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        batch_size_q, seq_len_q, _ = query.shape

        q = self.w_q(query)
        q = q.view(batch_size_q, seq_len_q, self.n_heads, self.head_dim).transpose(1, 2)

        if key_value is not None:
            batch_size_kv, seq_len_kv, _ = key_value.shape
            k = self.w_k(key_value)
            v = self.w_v(key_value)
            k = k.view(batch_size_kv, seq_len_kv, self.n_heads, self.head_dim).transpose(1, 2)
            v = v.view(batch_size_kv, seq_len_kv, self.n_heads, self.head_dim).transpose(1, 2)

            if self.use_rope:
                cos, sin = rope_emb
                q, k = apply_rotary_emb(q, k, cos, sin)

            if past_key_value is not None:
                # Self-attention incremental: append new K/V to cached
                k = torch.cat([past_key_value[0], k], dim=2)
                v = torch.cat([past_key_value[1], v], dim=2)
        elif past_key_value is not None:
            # Static KV from cache (cross-attention reuse, which has no RoPE): skip K/V computation
            k, v = past_key_value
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
            is_causal=is_causal if past_key_value is None else False,
            dropout_p=self.dropout if self.training else 0.0,
        )

        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size_q, seq_len_q, -1)
        output = self.w_o(attn_output)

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
        write_index: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Position-indexed self-attention for one new token per row (seq_len_q == 1), each row at its own
        position. Writes the new K/V into the preallocated buffers at each row's slot (``write_index``,
        replacing the dynamic ``torch.cat`` grow), then reads only the slots [0, live) under ``attn_mask``
        (``(batch, 1, 1, live)``, slots past a row's position masked)."""
        batch_size_q, seq_len_q, _ = query.shape
        q = self.w_q(query).view(batch_size_q, seq_len_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(query).view(batch_size_q, seq_len_q, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(query).view(batch_size_q, seq_len_q, self.n_heads, self.head_dim).transpose(1, 2)
        if self.use_rope:
            cos, sin = rope_emb
            q, k = apply_rotary_emb(q, k, cos, sin)
        k_buf.scatter_(2, write_index, k)
        v_buf.scatter_(2, write_index, v)
        live = attn_mask.shape[-1]
        attn_output = F.scaled_dot_product_attention(q, k_buf[:, :, :live], v_buf[:, :, :live], attn_mask=attn_mask)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size_q, seq_len_q, -1)
        return self.w_o(attn_output)

    def forward_static_cross(
        self,
        query: torch.Tensor,
        encoder_memory: torch.Tensor,
        ca_holder: list,
    ) -> torch.Tensor:
        """Cross-attention against the STATIC encoder memory: K/V are computed once and cached in
        ``ca_holder`` (a 1-element list), reused every decode step. Cross-attn uses no RoPE.

        The cached K/V hold one memory for every row (batch 1) or one per row; a step of fewer rows than they hold
        reads the leading rows (the decode moves the rows that still hold a draw to the front)."""
        batch_size_q, seq_len_q, _ = query.shape
        cached = ca_holder[0]
        if cached is None:
            bk, sk, _ = encoder_memory.shape
            k = self.w_k(encoder_memory).view(bk, sk, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.w_v(encoder_memory).view(bk, sk, self.n_heads, self.head_dim).transpose(1, 2)
            cached = (k, v)
            ca_holder[0] = cached
        k, v = cached
        q = self.w_q(query).view(batch_size_q, seq_len_q, self.n_heads, self.head_dim).transpose(1, 2)
        # Ensure K/V batch dim matches Q. One memory for every row: a stride-0 view, so satisfying the shape
        # contract costs no copy (and no kernel, so it is not cached).
        if k.shape[0] == 1:
            k = k.expand(batch_size_q, -1, -1, -1)
            v = v.expand(batch_size_q, -1, -1, -1)
        else:
            k = k[:batch_size_q]
            v = v[:batch_size_q]
        attn_output = F.scaled_dot_product_attention(q, k, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size_q, seq_len_q, -1)
        return self.w_o(attn_output)


class TransformerDecoderBlock(nn.Module):
    """Pre-norm transformer decoder block: RoPE self-attention, cross-attention to the encoder memory
    (no RoPE) and a feed-forward network, each behind an RMSNorm, with optional checkpointing."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        ffn_hidden_dim: Optional[int] = None,
        dropout: float = 0.0,
        use_checkpointing: bool = False,
    ):
        super().__init__()
        self.use_checkpointing = use_checkpointing

        self.self_attn_norm = RMSNorm(dim)
        self.self_attention = Attention(dim=dim, n_heads=n_heads, dropout=dropout, use_rope=True)

        self.cross_attn_norm = RMSNorm(dim)
        self.cross_attention = Attention(dim=dim, n_heads=n_heads, dropout=dropout, use_rope=False)

        self.ffn_norm = RMSNorm(dim)
        self.ffn = FeedForward(dim=dim, hidden_dim=ffn_hidden_dim, dropout=dropout)

    def _forward(
        self,
        x: torch.Tensor,
        encoder_memory: torch.Tensor,
        rope_emb: Tuple[torch.Tensor, torch.Tensor],
        past_key_value: Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]]:
        sa_past = past_key_value[0] if past_key_value is not None else None
        ca_past = past_key_value[1] if past_key_value is not None else None

        normed_x = self.self_attn_norm(x)
        sa_out = self.self_attention(normed_x, normed_x, rope_emb=rope_emb, is_causal=True, past_key_value=sa_past, use_cache=use_cache)
        if use_cache:
            sa_out, sa_cache = sa_out
        x = x + sa_out

        # When cross-attention cache is available, pass key_value=None to reuse cached K/V
        ca_key_value = None if ca_past is not None else encoder_memory
        ca_out = self.cross_attention(self.cross_attn_norm(x), ca_key_value, rope_emb=rope_emb, past_key_value=ca_past, use_cache=use_cache)
        if use_cache:
            ca_out, ca_cache = ca_out
        x = x + ca_out

        x = x + self.ffn(self.ffn_norm(x))

        if use_cache:
            return x, (sa_cache, ca_cache)
        return x

    def forward(
        self,
        x: torch.Tensor,
        encoder_memory: torch.Tensor,
        rope_emb: Tuple[torch.Tensor, torch.Tensor],
        past_key_value: Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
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
                return cast(torch.Tensor, self._forward(x, encoder_memory, (cos, sin)))

            return checkpoint(ckpt_fn, x, encoder_memory, cos, sin, use_reentrant=False)

        return self._forward(x, encoder_memory, rope_emb, past_key_value=past_key_value, use_cache=use_cache)

    def forward_static(
        self,
        x: torch.Tensor,
        encoder_memory: torch.Tensor,
        rope_emb: Tuple[torch.Tensor, torch.Tensor],
        sa_buf: Tuple[torch.Tensor, torch.Tensor],
        ca_holder: list,
        write_index: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Static decode step. Mirrors ``_forward`` but with position-indexed in-place KV writes (each row at
        its own position) instead of the dynamic cat-grow + active-row gather."""
        normed_x = self.self_attn_norm(x)
        sa_out = self.self_attention.forward_static_self(normed_x, rope_emb, sa_buf[0], sa_buf[1], write_index, attn_mask)
        x = x + sa_out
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
