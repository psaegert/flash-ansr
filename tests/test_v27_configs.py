"""configs/v27.0-M-lc is v25.0-T8.3-M with a stated list of changes, and nothing else.

The changes: exact numbers in the targets (uint_frac_exact), 24 inputs, noise levels from a power law with one
rounding per noise draw, recording (rounded columns and rounded constants), the exact clean target, the one-rounding
support, batched trials, a 1,024-token decoder with activation checkpointing, length_split, overlong: redraw, and a
500k-step schedule. Every other key of every file holds v25.0-T8.3-M's value. The last test draws one batch from the
configured stream (holdout list off), so the configs are read by the code that trains on them.
"""
from __future__ import annotations

import os
import shutil
from typing import Any

import pytest
import yaml

from flash_ansr import FlashANSRDataset, get_path
from flash_ansr.train.train import _length_split
from flash_ansr.utils import numerals

FILES = ("model.yaml", "train.yaml", "dataset_train.yaml", "dataset_val.yaml", "catalog_train.yaml", "tokenizer.yaml")
NEW = "v27.0-M-lc"
BASE = "v25.0-T8.3-M"
VARIABLES = [f"x{i}" for i in range(1, 25)]

POWER_Y = {"name": "power", "lo": 1.0e-16, "hi": 0.3, "exponent": -0.913}
POWER_X = {"name": "power", "lo": 1.0e-16, "hi": 0.1, "exponent": -0.913}
RECORDING = {"p_rounded": 0.5, "p_significant": 0.6, "digits": [2, 8], "relative_step": [1.0e-6, 1.0e-1],
             "p_setting": 0.5}
STREAM_CHANGES = {
    ("overlong",): "redraw",
    ("source", "sampling", "batch_trials"): True,
    ("source", "sampling", "exact_y"): {"noise_below": 1.0e-12, "row_seconds": 5.0},
    ("source", "sampling", "noise", "addition"): "once_rounded",
    ("source", "sampling", "noise", "level"): POWER_Y,
    ("source", "sampling", "noise", "p_clean"): 0.2,
    ("source", "sampling", "noise", "x", "level"): POWER_X,
    ("source", "sampling", "recording"): RECORDING,
}
#: Per file: the keys that differ from v25.0-T8.3-M, and the value each holds.
CHANGES: dict[str, dict[tuple[str, ...], Any]] = {
    "model.yaml": {("decoder_max_seq_len",): 1024, ("encoder_max_n_variables",): 25, ("use_checkpointing",): True},
    "train.yaml": {
        ("length_split",): {"above_tokens": 512, "micro_batches": 2},
        ("lr_schedule",): [[0, 0.0], [15000, "1e-4"], [400000, "1e-4"], [500000, 0.0]],
        ("steps",): 500000,
    },
    "dataset_train.yaml": STREAM_CHANGES,
    "dataset_val.yaml": STREAM_CHANGES,
    "catalog_train.yaml": {
        ("literal_prior",): {
            "name": "recorded",
            "kwargs": {"base": {"name": "cauchy", "kwargs": {"loc": 0, "scale": 5}},
                       "p_full": 0.5, "digits_low": 1, "digits_high": 8},
        },
        ("support_sampler", "support_prior", "kwargs", "base_dist_name"): "uniform_real",
        ("variables",): VARIABLES,
    },
    "tokenizer.yaml": {("constants_format",): numerals.EXACT_FORMAT, ("special_tokens",): None, ("variables",): VARIABLES},
}


def _load(size: str, name: str) -> dict[str, Any]:
    with open(get_path("configs", size, name)) as handle:
        return yaml.safe_load(handle)


def _get(config: dict[str, Any], path: tuple[str, ...]) -> Any:
    for key in path:
        if not isinstance(config, dict) or key not in config:
            return "<absent>"
        config = config[key]
    return config


def _without(config: Any, paths: list[tuple[str, ...]]) -> Any:
    """``config`` with the keys at ``paths`` removed (a path's missing parents are fine)."""
    if not isinstance(config, dict):
        return config
    out = {}
    for key, value in config.items():
        if (key,) in paths:
            continue
        deeper = [path[1:] for path in paths if len(path) > 1 and path[0] == key]
        out[key] = _without(value, deeper) if deeper else value
    return out


@pytest.mark.parametrize("name", FILES)
def test_each_file_is_the_base_file_up_to_its_listed_changes(name: str) -> None:
    changes = list(CHANGES[name])
    assert _without(_load(NEW, name), changes) == _without(_load(BASE, name), changes)


@pytest.mark.parametrize("name", FILES)
def test_each_listed_change_holds_its_value(name: str) -> None:
    new, base = _load(NEW, name), _load(BASE, name)
    for path, value in CHANGES[name].items():
        assert _get(new, path) != _get(base, path), path
        if value is not None:
            assert _get(new, path) == value, path


def test_the_vocabulary_adds_exactly_the_digit_tokens() -> None:
    new, base = _load(NEW, "tokenizer.yaml")["special_tokens"], _load(BASE, "tokenizer.yaml")["special_tokens"]
    assert [token for token in new if token not in base] == [*numerals.DIGIT_TOKENS, numerals.EXPONENT_TOKEN]
    assert [token for token in new if token in base] == base


def test_the_length_split_reads() -> None:
    assert _length_split(_load(NEW, "train.yaml")["length_split"]) == (512, 2)
    assert _load(NEW, "train.yaml").get("gradient_accumulation_steps", 1) == 1


def test_the_holdout_list_stays_local() -> None:
    assert _load(NEW, "catalog_train.yaml")["holdout_pools"] == "./holdout.local.yaml"
    assert not os.path.exists(get_path("configs", NEW, "holdout.local.yaml"))


def test_the_stream_draws_a_batch(tmp_path: Any) -> None:
    """The configured training stream, holdout list off: targets within the decoder, values counted, none redrawn."""
    for name in FILES:
        shutil.copy(get_path("configs", NEW, name), tmp_path / name)
    catalog = _load(NEW, "catalog_train.yaml")
    catalog["holdout_pools"] = []
    with open(tmp_path / "catalog_train.yaml", "w") as handle:
        yaml.safe_dump(catalog, handle, sort_keys=False)
    max_seq_len = _load(NEW, "model.yaml")["decoder_max_seq_len"]
    with FlashANSRDataset.from_config(str(tmp_path / "dataset_train.yaml")) as dataset:
        assert dataset.overlong == "redraw"
        pad = dataset.tokenizer["<pad>"]
        for batch in dataset.iterate(steps=1, batch_size=8, num_workers=1, seed=0, max_seq_len=max_seq_len):
            assert int((batch["input_ids"] != pad).sum(dim=1).max()) <= max_seq_len
            assert batch["x_tensors"].shape[-1] == len(VARIABLES)
        counters = dict(dataset.stream_counters)
    assert counters["n_overlong_redrawn"] == 0
    assert counters["n_fittable_values"] + counters["n_fittable_placeholders"] > 0
    assert counters["n_fittable_pi"] == 0
