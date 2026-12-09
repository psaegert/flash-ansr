"""Missing input values in the training stream (``missing_values`` in the dataset config).

Real tables have holes. With ``absent_inputs: 'zero'`` the encoder reads a number it does not know as all-zero bits,
the same way it reads an unused column or an absent error bar, so a hole can be shown to it as it is.

The prior, per instance:

- with probability ``p_instance`` the instance has missing input values; otherwise it is complete;
- it then draws a rate ``r``, log-uniform on ``[rate_min, rate_max]``;
- every visible input column (the law's own and its distractors alike, so a hole cannot tell them apart) draws its
  own rate ``r_c ~ Uniform(0, 2 r)``, and each of its values is missing independently with probability ``r_c``.

Missingness is completely at random. A missing value is always a whole number (its error bars go with it), never
part of one. y is never missing: a row without y says nothing about the law.
"""
from collections.abc import Sequence
from typing import Any

import numpy as np

#: The ``missing_values`` keys. Pinned explicitly in the config, never defaulted, like the other priors.
MISSING_VALUES_KEYS = ("p_instance", "rate_min", "rate_max")

#: Worker health counters: instances that got missing values, and how many values went missing.
MISSING_COUNTER_KEYS = ("n_missing_instances", "n_missing_values")

#: How absent inputs reach the encoder: ``nan_bits`` (unused columns written as 0.0 and absent bars as NaN, each read
#: through its bit pattern -- the encoding before this option) or ``zero`` (every absent input written as NaN and
#: read as all-zero bits; needs a model built with ``encoder_absent_inputs: zero``).
ABSENT_INPUTS = ("nan_bits", "zero")


def validate_missing_values(raw: "dict[str, Any] | None") -> "dict[str, float] | None":
    """The ``missing_values`` config: exactly :data:`MISSING_VALUES_KEYS`, with 0 < rate_min <= rate_max <= 0.5
    (so a column rate ``r_c <= 2 r`` stays a probability)."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"missing_values must be a mapping, got {raw!r}")
    if set(raw) != set(MISSING_VALUES_KEYS):
        raise ValueError(f"missing_values must carry exactly {sorted(MISSING_VALUES_KEYS)} (got {sorted(raw)}); "
                         f"priors are pinned explicitly, never defaulted")
    out = {key: float(raw[key]) for key in MISSING_VALUES_KEYS}
    if not 0.0 <= out["p_instance"] <= 1.0:
        raise ValueError(f"missing_values.p_instance must be a probability, got {raw['p_instance']!r}")
    if not 0.0 < out["rate_min"] <= out["rate_max"] <= 0.5:
        raise ValueError(f"missing_values needs 0 < rate_min <= rate_max <= 0.5, got {out['rate_min']}, "
                         f"{out['rate_max']}")
    return out


def draw_missing(n_rows: int, n_columns: int, visible: Sequence[int], rng: np.random.Generator,
                 cfg: "dict[str, float]") -> "np.ndarray | None":
    """An ``(n_rows, n_columns)`` boolean mask of missing input values over the ``visible`` columns, or None when
    the instance stays complete (or nothing is missing after all)."""
    if not len(visible) or rng.random() >= cfg["p_instance"]:
        return None
    rate = float(np.exp(rng.uniform(np.log(cfg["rate_min"]), np.log(cfg["rate_max"]))))
    columns = np.asarray(list(visible), dtype=np.int64)
    column_rates = rng.uniform(0.0, 2.0 * rate, size=len(columns))
    mask = np.zeros((n_rows, n_columns), dtype=bool)
    mask[:, columns] = rng.random((n_rows, len(columns))) < column_rates
    return mask if mask.any() else None


def encoder_view(x: np.ndarray, bars: "np.ndarray | None", visible: Sequence[int],
                 missing: "np.ndarray | None") -> "tuple[np.ndarray, np.ndarray | None]":
    """The inputs as the encoder reads them under ``absent_inputs: 'zero'``: every column that is not ``visible``
    and every ``missing`` value become NaN, and so do a missing value's error bars. Copies; the inputs are not
    changed. ``bars`` is ``(n, d + 1, 2)``; y and its bars are never touched."""
    out = np.full(x.shape, np.nan, dtype=x.dtype)
    columns = np.asarray(list(visible), dtype=np.int64)
    out[:, columns] = x[:, columns]
    out_bars = None if bars is None else bars.copy()
    if missing is not None:
        out[missing] = np.nan
        if out_bars is not None:
            out_bars[:, : missing.shape[1]][missing] = np.nan
    return out, out_bars
