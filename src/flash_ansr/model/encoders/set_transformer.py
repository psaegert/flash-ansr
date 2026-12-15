"""Set Transformer encoder building blocks."""
import math
import warnings
from typing import List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from flash_ansr.model.common import FeedForward, RMSSetNorm
from flash_ansr.model.encoders.base import SetEncoder


def _projection_bias(dim_out: int, fan_in: int) -> nn.Parameter:
    """A projection bias drawn as ``nn.Linear`` draws its own: uniform on +-1/sqrt(fan_in)."""
    bound = 1.0 / math.sqrt(fan_in)
    return nn.Parameter(torch.empty(dim_out).uniform_(-bound, bound))


class MultiheadAttentionBlock(nn.Module):
    """Multi-head attention building block.

    Parameters
    ----------
    dim_q : int
        Dimensionality of the query input.
    dim_kv : int
        Dimensionality of the key/value input.
    dim_out : int
        Output dimensionality of the attention projection.
    n_heads : int
        Number of attention heads.
    dropout : float, optional
        Dropout probability applied inside scaled dot-product attention. Defaults to ``0.0``.
    bias : bool, optional
        Whether the query, value and output projections carry a bias. Keys never do (see ``__init__``).
        Defaults to ``True``.
    is_self_attention : bool, optional
        When ``True``, query/key/value share projections and ``dim_q`` must equal ``dim_kv``. Defaults to ``False``.
    query_is_projected : bool, optional
        Expect the provided query to already match ``dim_out`` (used by modules with learned seed vectors). Defaults to ``False``.
    """
    def __init__(
        self,
        dim_q: int,
        dim_kv: int,
        dim_out: int,
        n_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        is_self_attention: bool = False,
        query_is_projected: bool = False,
    ):
        super().__init__()
        if dim_out % n_heads != 0:
            raise ValueError(f"dim_out ({dim_out}) must be divisible by n_heads ({n_heads})")

        self.n_heads = n_heads
        self.head_dim = dim_out // n_heads
        self.dropout = dropout
        self.is_self_attention = is_self_attention
        self.query_is_projected = query_is_projected

        # No key bias: the attention reads a set, so its keys carry no position, and a key bias b adds the same
        # q . b to every logit of a query, which softmax cancels (its gradient is zero in exact arithmetic). The fused
        # projections are therefore built without a bias, and the query and value biases are added after the split.
        self.q_bias: Optional[nn.Parameter] = None
        if self.is_self_attention:
            if dim_q != dim_kv:
                raise ValueError("For self-attention, dim_q must be equal to dim_kv.")
            self.w_qkv = nn.Linear(dim_q, 3 * dim_out, bias=False)
            self.q_bias = _projection_bias(dim_out, dim_q) if bias else None
        else:
            if self.query_is_projected:
                # If query is pre-projected, its dimension must match dim_out
                if dim_q != dim_out:
                    raise ValueError(f"If query_is_projected, dim_q ({dim_q}) must equal dim_out ({dim_out})")
                self.w_q = nn.Identity()
            else:
                self.w_q = nn.Linear(dim_q, dim_out, bias=bias)  # type: ignore
            self.w_kv = nn.Linear(dim_kv, 2 * dim_out, bias=False)
        self.v_bias = _projection_bias(dim_out, dim_kv) if bias else None

        self.w_o = nn.Linear(dim_out, dim_out, bias=bias)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute attention between ``query`` and ``key_value``.

        Parameters
        ----------
        query : torch.Tensor
            Tensor of shape ``(batch, len_q, dim_q)`` containing the query set.
        key_value : torch.Tensor
            Tensor of shape ``(batch, len_kv, dim_kv)`` providing keys and values.
        attn_mask : torch.Tensor, optional
            Optional mask broadcastable to ``(batch, n_heads, len_q, len_kv)``. ``0`` entries
            are treated as padded positions and excluded from attention.

        Returns
        -------
        torch.Tensor
            Attention output of shape ``(batch, len_q, dim_out)``.
        """
        batch_size, seq_len_q, _ = query.shape
        seq_len_kv = key_value.shape[1]

        if self.is_self_attention:
            q, k, v = self.w_qkv(query).chunk(3, dim=-1)
        else:
            q = self.w_q(query)  # This will be an identity operation if query_is_projected
            k, v = self.w_kv(key_value).chunk(2, dim=-1)
        if self.q_bias is not None:
            q = q + self.q_bias
        if self.v_bias is not None:
            v = v + self.v_bias

        q = q.view(batch_size, seq_len_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len_kv, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len_kv, self.n_heads, self.head_dim).transpose(1, 2)

        # Reshape mask for PyTorch's SDPA (scaled dot-product attention).
        # Input mask is (B, L_kv). We need it to be broadcastable to (B, H, L_q, L_kv).
        # Reshaping to (B, 1, 1, L_kv) achieves this broadcasting while keeping head sharing cheap.
        if attn_mask is not None:
            if attn_mask.dim() == 2:
                attn_mask = attn_mask.view(batch_size, 1, 1, seq_len_kv)
            # If the mask is for self-attention (e.g., 4D), we can use it directly.

        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )

        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len_q, -1)
        return self.w_o(attn_output)


class MAB(nn.Module):
    """Multi-head attention block with residual feed-forward refinement.

    The block is pre-norm (``x + sub(norm(x))``) with mask-aware RMS set norms (:class:`RMSSetNorm`) before the
    attention's query, its keys and values (cross-attention only: self-attention projects them from the query
    stream) and the feed-forward network. Given a ``query_mask``, the query-stream norms compute their statistics
    over the valid rows only and the sub-layer outputs are zeroed on padded rows, so a zero-padded set encodes as
    the same set unpadded.

    Parameters
    ----------
    dim_q : int
        Dimensionality of the query input.
    dim_kv : int
        Dimensionality of the key/value input.
    dim : int
        Output dimensionality of the block.
    n_heads : int
        Number of attention heads.
    ffn_hidden_dim : int, optional
        Hidden dimensionality of the feed-forward network. Defaults to ``None`` which
        selects an implementation-specific width.
    dropout : float, optional
        Dropout probability applied to attention and feed-forward layers. Defaults to ``0.0``.
    use_checkpointing : bool, optional
        Enable gradient checkpointing to reduce memory footprint during training. Defaults to ``False``.
    is_self_attention : bool, optional
        Treat the block as self-attention when ``True``. Defaults to ``False``.
    query_is_projected : bool, optional
        Whether the query already matches the output dimensionality. Defaults to ``False``.
    """
    def __init__(
        self,
        dim_q: int,
        dim_kv: int,
        dim: int,
        n_heads: int,
        ffn_hidden_dim: Optional[int] = None,
        dropout: float = 0.0,
        use_checkpointing: bool = False,
        is_self_attention: bool = False,
        query_is_projected: bool = False,
    ):
        super().__init__()
        self.use_checkpointing = use_checkpointing

        self.norm_q = RMSSetNorm(dim_q)
        # Self-attention projects its keys and values from the query stream (one fused w_qkv), so it reads no
        # key/value input and builds no norm for one.
        self.norm_kv = None if is_self_attention else RMSSetNorm(dim_kv)

        self.attention = MultiheadAttentionBlock(
            dim_q=dim_q,
            dim_kv=dim_kv,
            dim_out=dim,
            n_heads=n_heads,
            dropout=dropout,
            is_self_attention=is_self_attention,
            query_is_projected=query_is_projected,
        )

        self.norm_ffn = RMSSetNorm(dim)
        self.ffn = FeedForward(dim=dim, hidden_dim=ffn_hidden_dim, dropout=dropout)

    def _forward(self, query: torch.Tensor, key_value: torch.Tensor, attn_mask: Optional[torch.Tensor] = None, query_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Internal forward pass supporting gradient checkpointing."""
        row_mask: Optional[torch.Tensor] = None
        if query_mask is not None:
            if query_mask.dim() != 2:
                raise ValueError(
                    f"query_mask must be 2D (batch, len_q); got shape {tuple(query_mask.shape)}. "
                    f"Higher-rank attention masks cannot be reused as query-row masks."
                )
            if query_mask.dtype != torch.bool:
                query_mask = query_mask != 0
            row_mask = query_mask.unsqueeze(-1)
        # Pre-norm: x + sub(norm(x)). The query-stream norms read the valid query rows only.
        q_norm = self.norm_q(query, attn_mask=query_mask)

        # Padded keys are left out of the key/value norm's statistics. Self-attention reads its keys and values
        # from the query stream; the key/value argument then carries only the set length.
        kv_norm = q_norm if self.norm_kv is None else self.norm_kv(key_value, attn_mask=attn_mask)

        attn_output = self.attention(q_norm, kv_norm, attn_mask=attn_mask)
        if row_mask is not None:
            # Padded query rows produce nonzero attention outputs through the projection
            # biases; zero them so the residual stream stays exactly zero on padding and
            # downstream set statistics see only valid rows.
            attn_output = attn_output * row_mask
        query = query + attn_output

        q_norm = self.norm_ffn(query, attn_mask=query_mask)
        ffn_output = self.ffn(q_norm)
        if row_mask is not None:
            # Keeps padded rows exactly zero whatever the feed-forward network computes from them.
            ffn_output = ffn_output * row_mask
        query = query + ffn_output
        return query

    def forward(self, query: torch.Tensor, key_value: torch.Tensor, attn_mask: Optional[torch.Tensor] = None, query_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Run attention and feed-forward refinement with optional checkpointing.

        Parameters
        ----------
        query : torch.Tensor
            Tensor of shape ``(batch, len_q, dim_q)`` containing the queries.
        key_value : torch.Tensor
            Tensor of shape ``(batch, len_kv, dim_kv)`` containing keys and values.
        attn_mask : torch.Tensor, optional
            Optional padding mask broadcastable to ``(batch, n_heads, len_q, len_kv)``.
            Describes the KEY/VALUE stream (masked keys are excluded from attention and
            from SetNorm statistics on the kv side).
        query_mask : torch.Tensor, optional
            Optional padding mask of shape ``(batch, len_q)`` describing the QUERY stream: the
            query-stream set norms compute their statistics over valid rows only, and sub-layer
            outputs are zeroed on padded query rows.

        Returns
        -------
        torch.Tensor
            Output tensor of shape ``(batch, len_q, dim)``.
        """
        if self.use_checkpointing and self.training:
            # Pass masks through checkpointing
            return checkpoint(self._forward, query, key_value, attn_mask, query_mask, use_reentrant=False)
        else:
            return self._forward(query, key_value, attn_mask, query_mask)


class SAB(nn.Module):
    """Self-attention block operating on set elements."""

    def __init__(self, dim: int, n_heads: int, ffn_hidden_dim: Optional[int] = None, dropout: float = 0.0, use_checkpointing: bool = False):
        super().__init__()
        self.mab = MAB(
            dim_q=dim, dim_kv=dim, dim=dim, n_heads=n_heads,
            ffn_hidden_dim=ffn_hidden_dim, dropout=dropout,
            use_checkpointing=use_checkpointing,
            is_self_attention=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply self-attention to a dense set representation.

        Parameters
        ----------
        x : torch.Tensor
            Tensor of shape ``(batch, set_len, dim)`` containing set elements with no padding.

        Returns
        -------
        torch.Tensor
            Tensor of shape ``(batch, set_len, dim)`` after self-attention.
        """
        # SAB operates on the dense, fixed-size set emitted by PMA, so no mask is required here.
        return self.mab(x, x)


class ISAB(nn.Module):
    """Induced Set Attention Block with shared inducing points across the batch.

    In ``mab_self`` the (possibly zero-padded) input set is the QUERY stream: the set's padding mask
    is its query mask, so the query-stream set norms compute their shared statistics over valid rows
    only. ``mab_cross`` needs no query mask (its queries are the dense inducing points) and receives
    the set mask on its key/value stream.
    """

    def __init__(self, dim_in: int, dim_out: int, n_heads: int, n_inducing_points: int, ffn_hidden_dim: Optional[int] = None, dropout: float = 0.0, use_checkpointing: bool = False):
        super().__init__()
        self.inducing_points = nn.Parameter(torch.randn(1, n_inducing_points, dim_out))
        nn.init.xavier_uniform_(self.inducing_points)

        self.mab_cross = MAB(
            dim_q=dim_out, dim_kv=dim_in, dim=dim_out, n_heads=n_heads,
            ffn_hidden_dim=ffn_hidden_dim, dropout=dropout,
            use_checkpointing=use_checkpointing, is_self_attention=False,
            query_is_projected=True,
        )
        self.mab_self = MAB(
            dim_q=dim_in, dim_kv=dim_out, dim=dim_out, n_heads=n_heads,
            ffn_hidden_dim=ffn_hidden_dim, dropout=dropout,
            use_checkpointing=use_checkpointing, is_self_attention=False,
        )

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Transform an input set using inducing points.

        Parameters
        ----------
        x : torch.Tensor
            Tensor of shape ``(batch, set_len, dim_in)`` representing the input set.
        attn_mask : torch.Tensor, optional
            Padding mask of shape ``(batch, set_len)`` with ``1`` for valid elements and ``0``
            for padded ones. It is also ``mab_self``'s query-row mask, so it must be 2D
            (enforced).

        Returns
        -------
        torch.Tensor
            Tensor of shape ``(batch, set_len, dim_out)`` containing the refined set representation.
        """
        batch_size = x.shape[0]
        inducing = self.inducing_points.expand(batch_size, -1, -1)

        # Inducing points attend to the input set x. Mask is applied to x (key/value).
        h = self.mab_cross(inducing, x, attn_mask=attn_mask)

        # Input set x attends to the dense inducing point representation h.
        # No mask is needed for the attention calculation itself, as h (key/value) is not padded.
        # The set's padding mask is passed as query_mask, so the query-stream set norms exclude
        # padded rows from their statistics.
        out = self.mab_self(x, h, query_mask=attn_mask)

        # Zero out the outputs corresponding to padded inputs to prevent information leakage
        # in residual connections and subsequent layers.
        if attn_mask is not None:
            out = out * attn_mask.unsqueeze(-1)

        return out


class PMA(nn.Module):
    """Pooling by multi-head attention module turning sets into fixed-size summaries."""

    def __init__(self, dim: int, n_heads: int, n_seeds: int, ffn_hidden_dim: Optional[int] = None, dropout: float = 0.0, use_checkpointing: bool = False):
        super().__init__()
        self.seed_vectors = nn.Parameter(torch.randn(1, n_seeds, dim))
        nn.init.xavier_uniform_(self.seed_vectors)

        self.mab = MAB(
            dim_q=dim, dim_kv=dim, dim=dim, n_heads=n_heads,
            ffn_hidden_dim=ffn_hidden_dim, dropout=dropout,
            use_checkpointing=use_checkpointing, is_self_attention=False,
            query_is_projected=True,
        )

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Aggregate a variable-sized set into ``n_seeds`` summary vectors.

        Parameters
        ----------
        x : torch.Tensor
            Tensor of shape ``(batch, set_len, dim)`` describing the input set.
        attn_mask : torch.Tensor, optional
            Padding mask broadcastable to ``(batch, 1, 1, set_len)``.

        Returns
        -------
        torch.Tensor
            Tensor of shape ``(batch, n_seeds, dim)`` representing pooled set summaries.
        """
        batch_size = x.shape[0]
        seeds = self.seed_vectors.expand(batch_size, -1, -1)
        # Seeds attend to the input set x. Mask is applied to x (key/value).
        return self.mab(seeds, x, attn_mask=attn_mask)


class SetTransformer(SetEncoder):
    """Implementation of the Set Transformer architecture.

    Every attention block is pre-norm with mask-aware RMS set norms (see :class:`MAB`), and an RMS set
    norm precedes the output projection.

    Parameters
    ----------
    input_dim : int
        Dimensionality of each element in the input set.
    output_dim : int or None
        Desired dimensionality for the final output. When ``None`` the model returns ``model_dim``.
    model_dim : int, optional
        Internal dimensionality used throughout the network. Defaults to ``256``.
    n_heads : int, optional
        Number of attention heads used in each block. Defaults to ``8``.
    n_isab : int, optional
        Number of induced set attention blocks. Defaults to ``2``.
    n_sab : int, optional
        Number of decoder self-attention blocks. Defaults to ``1``.
    n_inducing_points : int or list of int, optional
        Number of inducing points per ISAB. Passing an integer shares the value across blocks.
        Defaults to ``32``.
    n_seeds : int, optional
        Number of seed vectors in the pooling module. Defaults to ``1``.
    ffn_hidden_dim : int, optional
        Hidden dimensionality of feed-forward layers. Defaults to ``None`` for automatic choice.
    dropout : float, optional
        Dropout probability for attention and feed-forward layers. Defaults to ``0.0``.
    use_checkpointing : bool, optional
        Whether to apply gradient checkpointing in attention blocks. Defaults to ``False``.
    """

    def __init__(
        self, input_dim: int, output_dim: int | None, model_dim: int = 256, n_heads: int = 8,
        n_isab: int = 2, n_sab: int = 1, n_inducing_points: Union[int, List[int]] = 32,
        n_seeds: int = 1, ffn_hidden_dim: Optional[int] = None, dropout: float = 0.0,
        use_checkpointing: bool = False,
    ):
        super().__init__()
        if isinstance(n_inducing_points, int):
            n_inducing_points = [n_inducing_points] * n_isab

        self.embedding = nn.Linear(input_dim, model_dim)

        self.isabs = nn.ModuleList([
            ISAB(model_dim, model_dim, n_heads, n_ip, ffn_hidden_dim=ffn_hidden_dim, dropout=dropout, use_checkpointing=use_checkpointing)
            for n_ip in n_inducing_points
        ])
        self.pma = PMA(model_dim, n_heads, n_seeds, ffn_hidden_dim=ffn_hidden_dim, dropout=dropout, use_checkpointing=use_checkpointing)
        self.sabs = nn.ModuleList([
            SAB(model_dim, n_heads, ffn_hidden_dim=ffn_hidden_dim, dropout=dropout, use_checkpointing=use_checkpointing)
            for _ in range(n_sab)
        ])
        self.output_norm = RMSSetNorm(model_dim)

        if output_dim is not None:
            self.output = nn.Linear(model_dim, output_dim)
        else:
            self.output = nn.Linear(model_dim, model_dim)

        self.output_dim = output_dim if output_dim is not None else model_dim

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None,
                return_point_representations: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Encode a set into a fixed-size representation.

        Parameters
        ----------
        x : torch.Tensor
            Tensor of shape ``(batch, set_len, input_dim)`` representing the input set.
        attn_mask : torch.Tensor, optional
            Padding mask with ones for valid elements and zeros for padding. Accepts
            shape ``(batch, set_len)`` or any broadcastable variant.

        return_point_representations : bool, optional
            Also return the per-point representations after the ISAB stack (immediately
            before pooling), shape ``(batch, set_len, model_dim)`` with padded rows zeroed --
            the attach point for per-point heads. Defaults to ``False``.

        Returns
        -------
        torch.Tensor or tuple[torch.Tensor, torch.Tensor]
            Tensor of shape ``(batch, n_seeds, output_dim)`` containing set encodings; with
            ``return_point_representations`` a ``(encodings, point_representations)`` pair.
        """
        # Normalize the padding mask to bool. SDPA interprets FLOAT masks as ADDITIVE logit
        # biases (a 0/1 float mask therefore masks nothing); only bool masks exclude keys.
        # The standard pipeline (FlashANSRDataset.collate) already passes bool; coerce and warn
        # for any other caller so silent additive semantics cannot occur.
        if attn_mask is not None and attn_mask.dtype != torch.bool:
            warnings.warn(
                "SetTransformer received a non-bool attn_mask; coercing to bool (mask != 0). "
                "Float masks are interpreted by scaled_dot_product_attention as additive logit "
                "biases and would silently not mask padding. If you intended an ADDITIVE mask "
                "(0 = keep, -inf = drop), this coercion INVERTS it - pass a bool mask instead.",
                stacklevel=2,
            )
            attn_mask = attn_mask != 0

        x = self.embedding(x)

        # Apply mask to input features before encoder to zero out padding.
        if attn_mask is not None:
            x = x * attn_mask.unsqueeze(-1)

        for isab in self.isabs:
            x = isab(x, attn_mask=attn_mask)

        point_representations = x

        x = self.pma(x, attn_mask=attn_mask)

        # The decoder operates on the dense output of PMA, so no mask is needed.
        for sab in self.sabs:
            x = sab(x)

        x = self.output_norm(x)
        out = self.output(x)
        if return_point_representations:
            return out, point_representations
        return out
