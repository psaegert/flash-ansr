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
import os
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import yaml

#: The ``missing_values`` keys. Pinned explicitly in the config, never defaulted, like the other priors.
MISSING_VALUES_KEYS = ("p_instance", "rate_min", "rate_max")

#: The model.yaml key recording whether the encoder was trained on instances with missing values. fit() takes NaN in
#: X as a missing value only from a model that carries it as true (FlashANSRModel.trained_with_missing_values).
RECORD_KEY = "trained_with_missing_values"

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


def shows_missing_values(cfg: "dict[str, float] | None") -> bool:
    """Whether a validated ``missing_values`` config ever shows the encoder a missing value."""
    return cfg is not None and cfg["p_instance"] > 0.0


def record_trained_with_missing_values(directory: str, trained: "bool | None" = None) -> bool:
    """Write :data:`RECORD_KEY` into ``directory/model.yaml`` and return the value written.

    ``trained=None`` reads it off the ``dataset_train.yaml`` beside the model (a training checkpoint carries both):
    true when that config's ``missing_values`` prior shows the encoder missing values. The trainer writes the record
    into every checkpoint. A checkpoint saved before the record existed is marked with one line::

        python -c "from flash_ansr.data.missing_values import record_trained_with_missing_values as r; r('path/to/checkpoint')"

    Only the record's own line changes; every other line of model.yaml, comments included, is kept.
    """
    path = os.path.join(directory, "model.yaml")
    if trained is None:
        data_path = os.path.join(directory, "dataset_train.yaml")
        if not os.path.isfile(data_path):
            raise FileNotFoundError(f"No dataset_train.yaml beside {path} to read the training data from; "
                                    f"pass trained=True or trained=False.")
        with open(data_path) as fh:
            data_cfg: dict[str, Any] = yaml.safe_load(fh) or {}
        data_cfg = data_cfg.get("dataset") or data_cfg
        trained = shows_missing_values(validate_missing_values(data_cfg.get("missing_values")))
    with open(path) as fh:
        text = fh.read()
    model_cfg = yaml.safe_load(text) or {}
    if trained and model_cfg.get("encoder_absent_inputs", "nan_bits") != "zero":
        raise ValueError(f"{path} builds encoder_absent_inputs: {model_cfg.get('encoder_absent_inputs', 'nan_bits')}, "
                         f"which cannot show a missing value; only a model built with encoder_absent_inputs: zero can "
                         f"have been trained with missing values.")
    line = f"{RECORD_KEY}: {'true' if trained else 'false'}"
    pattern = re.compile(rf"^{RECORD_KEY}:.*$", re.MULTILINE)
    if pattern.search(text):
        text = pattern.sub(line, text, count=1)
    else:
        text = text + ("\n" if text and not text.endswith("\n") else "") + line + "\n"
    tmp = f"{path}.tmp"
    with open(tmp, "w") as fh:
        fh.write(text)
    os.replace(tmp, path)
    return bool(trained)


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
