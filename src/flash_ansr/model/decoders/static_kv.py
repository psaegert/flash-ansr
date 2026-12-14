"""Static-shape, position-indexed KV cache for the row-refill decode.

The default incremental decode (`use_cache=True`) GROWS the self-attention cache by `torch.cat` every
step and SHRINKS the batch to active rows by `index` gather -- both are dynamic shapes that (a) cost
~22% of the 1B decode wall (gather 1.54s + cat 0.31s, measured 2026-06-19) and (b) defeat CUDA-graph
capture (the graph re-records per decode length; `torch.compile(reduce-overhead)` measured 0.92x).

This module replaces that with a FIXED set of rows and a POSITION-INDEXED cache: per-layer self-attention
K/V live in a preallocated `(rows, n_heads, max_len, head_dim)` buffer. Every row decodes at its OWN
position (a row that finishes takes a new draw and starts again at the prefix length), so each step writes
a row's new K/V in place at that row's position, and attention reads the slots [0, live) under a per-row
causal mask (slots > the row's position masked). `live` covers every row's position; the decode loop keeps
it on the host and rounds it up to a bucket, so a step's shapes repeat. Cross-attention K/V (from the
static encoder memory) are computed once and reused.

A step covers the cache's LEADING rows: all of them until the queue of draws is empty, then (once enough draws have
ended) only the rows still holding a draw, which :meth:`StaticKVCache.compact` moves to the front. Its buffers never
move.

Scope: the deployed decoder configuration only -- pre-norm, RoPE on self-attention. The
static decode is gated by the model-config capability check. Quality bar = logits-allclose to
the dynamic cat-grow path at atol 1e-5.
"""
from __future__ import annotations

import torch


class StaticKVCache:
    """Preallocated position-indexed KV cache for a fixed set of `batch` decode rows.

    Self-attention: `sa_k[i]`, `sa_v[i]` are `(batch, n_heads, max_len, head_dim)`; a decode step writes each
    row's new K/V at that row's position. Cross-attention: `ca[i]` is a 1-element holder: `[None]` until
    :meth:`seed_rows` (or the first forward) fills it with `(k, v)` of shape `(1, n_heads, mem_len, head_dim)`
    (one memory for every row) or `(batch, ...)` (`cross_per_row`: one memory per draw), reused thereafter.
    A step of `b` rows reads and writes the leading `b` rows.
    """

    def __init__(
        self,
        n_layers: int,
        batch: int,
        n_heads: int,
        head_dim: int,
        max_len: int,
        device: torch.device,
        dtype: torch.dtype,
        cross_per_row: bool = False,
    ) -> None:
        self.n_layers = n_layers
        self.batch = batch
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.max_len = max_len
        self.device = device
        self.dtype = dtype
        self.cross_per_row = cross_per_row
        self.sa_k = [torch.zeros(batch, n_heads, max_len, head_dim, device=device, dtype=dtype) for _ in range(n_layers)]
        self.sa_v = [torch.zeros(batch, n_heads, max_len, head_dim, device=device, dtype=dtype) for _ in range(n_layers)]
        # cross-attn K/V holders: [None] until seeded from a prefill (or computed by the first forward).
        self.ca: list[list] = [[None] for _ in range(n_layers)]
        self._slots = torch.arange(max_len, device=device)

    def seed_rows(self, rows: torch.Tensor, past_key_values: list) -> None:
        """Copy a dynamic prefill cache (per layer `((sa_k, sa_v), (ca_k, ca_v))`) into `rows`: the prefill's
        self-attention K/V of length P go to the rows' slots [0, P).

        Cross-attention K/V: with `cross_per_row` (one encoder memory per draw) the prefill carries one per row
        and they are copied into per-row buffers, allocated at the first seed. Otherwise every row reads one
        memory: the prefill's batch-1 K/V are stored once and broadcast."""
        prefill_len = past_key_values[0][0][0].shape[2]
        for i, ((sa_k, sa_v), (ca_k, ca_v)) in enumerate(past_key_values):
            self.sa_k[i][rows, :, :prefill_len] = sa_k
            self.sa_v[i][rows, :, :prefill_len] = sa_v
            if not self.cross_per_row:
                if self.ca[i][0] is None:
                    self.ca[i][0] = (ca_k, ca_v)
                continue
            if self.ca[i][0] is None:
                shape = (self.batch,) + tuple(ca_k.shape[1:])
                self.ca[i][0] = (ca_k.new_zeros(shape), ca_v.new_zeros(shape))
            self.ca[i][0][0][rows] = ca_k
            self.ca[i][0][1][rows] = ca_v

    def compact(self, keep: torch.Tensor, slots: int) -> None:
        """Move the rows `keep` (ascending) to the front: row `keep[j]` becomes row `j`. Only the self-attention
        slots [0, `slots`) are moved, which must hold everything the kept rows have written; the per-row
        cross-attention K/V move whole. The rows after the kept ones keep stale K/V, which no step reads for a
        draw."""
        n = keep.shape[0]
        for i in range(self.n_layers):
            for buf in (self.sa_k[i], self.sa_v[i]):
                buf[:n, :, :slots] = buf[keep, :, :slots]
            if self.cross_per_row:
                for buf in self.ca[i][0]:
                    buf[:n] = buf[keep]

    def attend_mask(self, positions: torch.Tensor, live: int) -> torch.Tensor:
        """Boolean self-attention mask `(batch, 1, 1, live)`: True (attend) at slots [0, position] of each row.
        SDPA boolean convention: True = participate. `live` must exceed every position the step reads for."""
        return self._slots[:live].view(1, 1, 1, live) <= positions.view(-1, 1, 1, 1)

    def write_index(self, positions: torch.Tensor) -> torch.Tensor:
        """The scatter index `(batch, n_heads, 1, head_dim)` that writes each row's new K/V at its position."""
        return positions.view(-1, 1, 1, 1).expand(-1, self.n_heads, 1, self.head_dim)
