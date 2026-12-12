"""The T8.3 recipe's outputs are frozen while its code is pruned: the training stream, a small model's forward
pass and greedy decode, and one training step must stay what ``tests/data/golden_t83.pt`` recorded (see
``tests/data/make_golden_t83.py`` for what each record holds and how to regenerate it).

On CI the floating records are compared with tolerances that absorb another CPU's rounding (the optimizer's
Newton-Schulz runs in bfloat16, so the parameter change gets the widest one). ``FLASH_ANSR_GOLDEN_EXACT=1`` asks for
bit-equality instead, which is how a cut is checked on the machine that wrote the file.
"""
from __future__ import annotations

import importlib.util
import os
import warnings
from typing import Any

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location(
    "make_golden_t83", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "make_golden_t83.py"))
assert _SPEC is not None and _SPEC.loader is not None
kit = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(kit)

EXACT = os.environ.get("FLASH_ANSR_GOLDEN_EXACT") == "1"


def _close(actual: torch.Tensor, expected: torch.Tensor, rtol: float, atol: float) -> None:
    if EXACT:
        assert torch.equal(actual, expected)
    else:
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


@pytest.fixture(scope="module")
def golden() -> dict[str, Any]:
    return torch.load(kit.GOLDEN_PATH, weights_only=True)


@pytest.fixture(scope="module")
def stream_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], dict[str, Any], str]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        config_dir = kit.stream_config_dir(str(tmp_path_factory.mktemp("golden_t83")))
        record, first, _ = kit.stream_record(config_dir)
    finally:
        torch.set_num_threads(threads)
    return record, first, config_dir


@pytest.fixture(autouse=True)
def one_thread() -> Any:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


class TestStream:
    def test_the_stream_writes_the_same_sequences(self, golden: dict[str, Any],
                                                  stream_run: tuple[dict[str, Any], dict[str, Any], str]) -> None:
        record, expected = stream_run[0], golden["stream"]
        dropped = set(kit.DROPPED_BATCH_KEYS)
        assert set(record["integer"]) == set(expected["integer"]) - dropped
        assert set(record["floating"]) == set(expected["floating"]) - dropped
        assert record["other_keys"] == sorted(set(expected["other_keys"]) - dropped)
        for key, hashes in record["integer"].items():
            differing = [row for row, (a, b) in enumerate(zip(hashes, expected["integer"][key])) if a != b]
            assert len(hashes) == len(expected["integer"][key]) and not differing, (key, differing[:8])
        for key, moments in record["floating"].items():
            reference = expected["floating"][key]
            # The counts (entries, NaN, inf) are exact; the sums carry the platform's rounding.
            assert torch.equal(moments[:, :3], reference[:, :3]), key
            _close(moments[:, 3:], reference[:, 3:], rtol=1e-9, atol=1e-9)


class TestModel:
    @pytest.fixture(scope="class")
    def outputs(self, golden: dict[str, Any]) -> dict[str, Any]:
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            return kit.model_record(golden["model_inputs"])
        finally:
            torch.set_num_threads(threads)

    @pytest.mark.parametrize("name", ["logits", "memory", "outlier_scores"])
    def test_the_forward_pass_is_unchanged(self, golden: dict[str, Any], outputs: dict[str, Any], name: str) -> None:
        _close(outputs[name], golden["model"][name], rtol=1e-4, atol=1e-5)

    @pytest.mark.parametrize("mode", ["uncached", "cached"])
    def test_the_greedy_decode_is_unchanged(self, golden: dict[str, Any], outputs: dict[str, Any], mode: str) -> None:
        assert outputs["greedy"][mode] == golden["model"]["greedy"][mode]

    def test_every_golden_parameter_is_built_or_named_as_dropped(self, golden: dict[str, Any]) -> None:
        names = {kit.RENAMED.get(name, name) for name, _ in kit.small_model().named_parameters()}
        assert names == set(golden["train"]["delta"]) - set(kit.DROPPED)


def _report_float_drift(first: dict[str, Any], stored: dict[str, Any]) -> None:
    """Warn (not fail) when this machine's stream rounds the stored batch's floating data differently. The stream
    record gates data generation; the message counts, per tensor, the 64-bit values that differ, their differing
    bits, and the largest distance in units in the last place."""
    parts = []
    for key, value in stored.items():
        if not (isinstance(value, torch.Tensor) and value.dtype == torch.float64) or key not in first:
            continue
        current = first[key][:value.shape[0]]
        if current.shape != value.shape:
            continue
        a = current.contiguous().view(torch.int64)
        b = value.contiguous().view(torch.int64)
        differ = a != b
        if not bool(differ.any()):
            continue
        xor = (a ^ b)[differ].tolist()
        bits = sum(bin(word & 0xFFFFFFFFFFFFFFFF).count("1") for word in xor)
        same_sign = (a[differ] >= 0) == (b[differ] >= 0)
        ulps = (a[differ] - b[differ]).abs()[same_sign]
        largest = f"{int(ulps.max())} ulp" if ulps.numel() else "-"
        if not bool(same_sign.all()):
            largest += f", {int((~same_sign).sum())} sign changes"
        parts.append(f"{key} {int(differ.sum())}/{value.numel()} values, {bits} bits, max {largest}")
    if parts:
        warnings.warn("golden T8.3 train batch differs from the stored batch on this machine (the train record uses "
                      "the stored one): " + "; ".join(parts), stacklevel=2)


class TestTrainStep:
    def test_one_step_is_unchanged(self, golden: dict[str, Any],
                                   stream_run: tuple[dict[str, Any], dict[str, Any], str]) -> None:
        _, first, config_dir = stream_run
        stored = golden["train_batch"]
        _report_float_drift(first, stored)
        record = kit.train_record(config_dir, {key: value for key, value in stored.items()
                                               if key not in kit.DROPPED_BATCH_KEYS})
        expected = golden["train"]
        assert set(record["logged"]) == set(expected["logged"])
        for key, value in record["logged"].items():
            _close(torch.tensor(value), torch.tensor(expected["logged"][key]), rtol=1e-5, atol=1e-7)
        current = {kit.RENAMED.get(name, name): change for name, change in record["delta"].items()}
        assert set(current) == set(expected["delta"]) - set(kit.DROPPED)
        for name, (total, absolute) in current.items():
            golden_total, golden_absolute = expected["delta"][name]
            if EXACT:
                assert (total, absolute) == (golden_total, golden_absolute), name
                continue
            # bfloat16 Newton-Schulz: a few per cent per tensor on another CPU, far below what a changed recipe moves.
            assert abs(absolute - golden_absolute) <= 0.03 * golden_absolute + 1e-9, name
            assert abs(total - golden_total) <= 0.03 * golden_absolute + 1e-9, name
