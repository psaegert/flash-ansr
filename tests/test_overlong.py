"""A training sequence longer than ``max_seq_len``: ``overlong: raise`` (the default) stops the stream, ``redraw``
replaces the whole problem with the next draw and counts it. Nothing is ever truncated."""
from __future__ import annotations

import importlib.util
import os
from fractions import Fraction

import numpy as np
import pytest
import torch
import yaml
from test_exact_numbers import exact_tokenizer  # noqa: F401  (fixture)
from test_integer_numerals import numeral_tokenizer  # noqa: F401  (fixture)
from test_task_blocks import _source

from flash_ansr import FlashANSRDataset
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.utils import numerals

HERE = os.path.dirname(os.path.abspath(__file__))
_SPEC = importlib.util.spec_from_file_location("make_golden_t83", os.path.join(HERE, "data", "make_golden_t83.py"))
assert _SPEC is not None and _SPEC.loader is not None
kit = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(kit)

#: Short enough that most test problems are over it, long enough that some fit.
SHORT = 10


def _dataset(tokenizer: Tokenizer, **options: object) -> FlashANSRDataset:
    return FlashANSRDataset(source=_source(), tokenizer=tokenizer, target_dialect="tagged", **options)


def _batches(dataset: FlashANSRDataset, steps: int, max_seq_len: int) -> list[dict[str, np.ndarray]]:
    out = []
    for batch in dataset.iterate(steps=steps, batch_size=8, num_workers=1, seed=7, max_seq_len=max_seq_len):
        # The batch's tensors are views of the pool's shared buffers, which the worker overwrites: copy them now.
        out.append({key: value.detach().clone().numpy() for key, value in batch.items()
                    if isinstance(value, torch.Tensor)})
    return out


def test_raise_is_the_default(numeral_tokenizer: Tokenizer) -> None:  # noqa: F811
    with _dataset(numeral_tokenizer) as dataset:
        assert dataset.overlong == "raise"
        with pytest.raises(Exception, match="never truncates"):
            _batches(dataset, 2, SHORT)


def test_an_unknown_mode_is_refused(numeral_tokenizer: Tokenizer) -> None:  # noqa: F811
    with pytest.raises(ValueError, match="overlong must be one of"):
        _dataset(numeral_tokenizer, overlong="truncate")


@pytest.fixture(scope="module")
def t83_dir(tmp_path_factory: pytest.TempPathFactory) -> str:
    """The T8.3 recipe's configs (the golden stream's), with ``dataset_train.yaml`` as the recipe writes it."""
    return kit.stream_config_dir(str(tmp_path_factory.mktemp("overlong_t83")))


def _t83_stream(config_dir: str, overlong: str | None) -> tuple[list[dict[str, np.ndarray]], dict[str, int]]:
    """Two batches of the recipe's one-worker seeded training stream (the golden stream's seed and length), and its
    counters; ``overlong`` set in a copy of the dataset config, or left absent."""
    path = os.path.join(config_dir, "dataset_train.yaml")
    if overlong is not None:
        with open(path) as handle:
            config = yaml.safe_load(handle)
        config["overlong"] = overlong
        path = os.path.join(config_dir, f"dataset_train_{overlong}.yaml")
        with open(path, "w") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
    out = []
    with FlashANSRDataset.from_config(path) as dataset:
        for batch in dataset.iterate(steps=2, batch_size=16, num_workers=1, seed=kit.STREAM_SEED,
                                     max_seq_len=kit.MAX_SEQ_LEN):
            out.append({key: value.detach().clone().numpy() for key, value in batch.items()
                        if isinstance(value, torch.Tensor)})
        counters = dict(dataset.stream_counters)
    return out, counters


def _assert_same_batches(a: list[dict[str, np.ndarray]], b: list[dict[str, np.ndarray]]) -> None:
    assert len(a) == len(b) == 2
    for x, y in zip(a, b):
        assert x.keys() == y.keys()
        for key in x:
            assert x[key].tobytes() == y[key].tobytes(), key


def test_the_stream_is_unchanged_without_the_option(t83_dir: str) -> None:
    """An existing config, option absent and explicit ``raise``: the same batches, byte for byte, no new counter."""
    absent, absent_counters = _t83_stream(t83_dir, None)
    explicit, _ = _t83_stream(t83_dir, "raise")
    _assert_same_batches(absent, explicit)
    assert "n_overlong_redrawn" not in absent_counters


def test_redraw_changes_nothing_when_every_sequence_fits(t83_dir: str) -> None:
    plain, _ = _t83_stream(t83_dir, None)
    redraw, counters = _t83_stream(t83_dir, "redraw")
    assert counters["n_overlong_redrawn"] == 0
    _assert_same_batches(plain, redraw)


def test_redraw_replaces_and_counts_overlong_problems(numeral_tokenizer: Tokenizer) -> None:  # noqa: F811
    pad = numeral_tokenizer["<pad>"]
    with _dataset(numeral_tokenizer, overlong="redraw") as dataset:
        batches = _batches(dataset, 3, SHORT)
        counters = dict(dataset.stream_counters)
    rows = 0
    for batch in batches:
        lengths = (batch["input_ids"] != pad).sum(axis=1)
        assert lengths.max() <= SHORT
        rows += len(lengths)
    assert rows == 24
    # The case this test exists for: problems were over the length and were redrawn, not truncated.
    assert counters["n_overlong_redrawn"] > 0, counters


def _is_number(token: str) -> bool:
    try:
        Fraction(token)
    except (ValueError, ZeroDivisionError):
        return False
    return True


def test_redrawn_problems_are_not_counted(exact_tokenizer: Tokenizer) -> None:  # noqa: F811
    """The value counters describe the served targets only: a redrawn problem's sites never reach them."""
    vocab = list(exact_tokenizer.vocab)
    placeholders = values = 0
    with _dataset(exact_tokenizer, overlong="redraw") as dataset:
        for batch in dataset.iterate(steps=3, batch_size=8, num_workers=1, seed=7, max_seq_len=SHORT):
            for row in batch["input_ids"].tolist():
                tokens = [vocab[i] for i in row]
                body = numerals.realize_numbers(tokens[tokens.index("<expression>") + 1:tokens.index("</expression>")])
                assert body is not None
                placeholders += body.count("<constant>")
                values += sum(_is_number(token) for token in body)
        counters = dict(dataset.stream_counters)
    assert counters["n_overlong_redrawn"] > 0, counters
    assert placeholders > 0
    assert counters["n_fittable_placeholders"] == placeholders
    assert counters["n_fittable_values"] == values
