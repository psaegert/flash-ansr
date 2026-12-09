"""Error bars on x and y (owner 2026-12-05; design/T8.3_NOISE_AND_ERROR_BARS.md).

A bar is the exact 68.27 % central interval for a coordinate's TRUE value given its observation,
``[v_obs - lower, v_obs + upper]``, so a skewed noise gives asymmetric bars. symbolic-data's structure x shape noise
model simulates them (``Problem.y_err_*`` (n, 2), ``Problem.x_err_*`` (n, d, 2), NaN where a column carries none).

The encoder of a model built with ``encoder_error_bars`` reads, per point, ``[x, y, lower bars, upper bars]``: the
lower and upper bar of every input column and of y in the same IEEE-754 decomposition as the values. A missing bar
is NaN, whose bit pattern no finite bar shares, so "no bar given" and "a bar of 0" stay different statements without
a separate presence channel.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch

__all__ = ["problem_bars", "rescale_bars", "assemble_data", "bars_from_user", "truncate_x_err"]


def problem_bars(problem: Any, n_variables: int) -> np.ndarray | None:
    """``(n, n_variables + 1, 2)`` support bars, input columns then y, NaN where absent; None without any bar."""
    y_err = getattr(problem, "y_err_support", None)
    x_err = getattr(problem, "x_err_support", None)
    if y_err is None and x_err is None:
        return None
    n = int(problem.x_support.shape[0])
    bars = np.full((n, n_variables + 1, 2), np.nan, dtype=np.float64)
    if x_err is not None:
        x_err = np.asarray(x_err, dtype=np.float64)
        bars[:, : x_err.shape[1]] = x_err
    if y_err is not None:
        bars[:, -1] = np.asarray(y_err, dtype=np.float64).reshape(n, 2)
    return bars


def rescale_bars(bars: np.ndarray, variables: Sequence[str], z: Mapping[str, int], zy: int) -> np.ndarray:
    """Follow a change of units (``flash_ansr.data.units``: x columns times 2^z, y times 2^zy, exactly)."""
    out = bars.copy()
    column = {name: k for k, name in enumerate(variables)}
    for name, zv in z.items():
        if name in column and zv:
            out[:, column[name]] = np.ldexp(out[:, column[name]], int(zv))
    if zy:
        out[:, -1] = np.ldexp(out[:, -1], int(zy))
    return out


def assemble_data(x: torch.Tensor, y: torch.Tensor, err: torch.Tensor | None = None, *,
                  error_bars: bool) -> torch.Tensor:
    """The encoder's per-point input. ``x`` (B, N, d), ``y`` (B, N, 1), ``err`` (B, N, d + 1, 2) or None.
    Without ``error_bars``: ``[x, y]``. With it: ``[x, y, lower, upper]``, NaN where no bar is given."""
    data = torch.cat([x, y], dim=-1)
    if not error_bars:
        if err is not None and bool(torch.isfinite(err).any()):
            raise ValueError("error bars were given, but this model was built without encoder_error_bars")
        return data
    if err is None:
        nan = torch.full_like(data, float("nan"))
        return torch.cat([data, nan, nan], dim=-1)
    if err.shape[:-1] != data.shape or err.shape[-1] != 2:
        raise ValueError(f"error bars of shape {tuple(err.shape)} do not match data of shape {tuple(data.shape)}")
    err = err.to(dtype=data.dtype, device=data.device)
    return torch.cat([data, err[..., 0], err[..., 1]], dim=-1)


def mark_absent(x: torch.Tensor, err: torch.Tensor | None, n_columns: int) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The encoder's view for a model that reads absent inputs as zeros: every input column past the problem's own
    ``n_columns`` is NaN, and so are a missing value's error bars. ``x`` (n, d), ``err`` (n, d + 1, 2) or None.
    Copies; a NaN already in ``x`` (a missing value) stays."""
    x = x.clone()
    x[:, n_columns:] = float("nan")
    if err is None:
        return x, None
    err = err.clone()
    missing = torch.isnan(x)
    err[:, : x.shape[1]][missing] = float("nan")
    return x, err


def _per_point(value: Any, n: int, d: int, name: str) -> np.ndarray:
    """A scalar, a per-column (d,) vector or a per-point (n, d) array -> (n, d)."""
    a = np.asarray(value, dtype=np.float64)
    if a.ndim == 0:
        return np.full((n, d), float(a))
    if a.shape == (n, d):
        return a.copy()
    if a.ndim == 1 and d == 1 and a.shape[0] == n:      # one column (y, or a single input): per point
        return a.reshape(n, 1)
    if a.ndim == 1 and a.shape[0] == d:                 # several columns: per column (per point needs (n, d))
        return np.broadcast_to(a, (n, d)).copy()
    raise ValueError(f"{name}: expected a scalar, ({d},) or ({n}, {d}), got shape {a.shape}")


def bars_from_user(x_err: Any, y_err: Any, n: int, d: int) -> np.ndarray | None:
    """``(n, d + 1, 2)`` bars from ``fit(x_err=, y_err=)``. Each is None, a symmetric bar (scalar, per column or per
    point) or a ``(lower, upper)`` tuple of those. NaN marks a coordinate without bars; negative bars are refused."""
    if x_err is None and y_err is None:
        return None
    bars = np.full((n, d + 1, 2), np.nan, dtype=np.float64)
    for value, cols, name in ((x_err, slice(0, d), "x_err"), (y_err, slice(d, d + 1), "y_err")):
        if value is None:
            continue
        width = d if name == "x_err" else 1
        lo, hi = value if isinstance(value, tuple) else (value, value)
        bars[:, cols, 0] = _per_point(lo, n, width, name)
        bars[:, cols, 1] = _per_point(hi, n, width, name)
    if np.any(bars < 0.0):
        raise ValueError("error bars must be non-negative (NaN marks a coordinate without a bar)")
    return bars


def truncate_x_err(x_err: Any, width: int, keep: int) -> Any:
    """Follow ``fit``'s truncation of X from ``width`` to its first ``keep`` columns: every per-column or per-point
    part of ``x_err`` (a scalar applies to all columns and stays) loses the same columns."""
    if x_err is None or width <= keep:
        return x_err
    if isinstance(x_err, tuple):
        return tuple(truncate_x_err(part, width, keep) for part in x_err)
    a = np.asarray(x_err, dtype=np.float64)
    return a[..., :keep] if a.ndim >= 1 and a.shape[-1] == width else x_err
