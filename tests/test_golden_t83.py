"""The T8.3 recipe's outputs are frozen while its code is pruned: the training stream, a small model's forward
pass and greedy decode, and one training step must stay what ``tests/data/golden_t83.pt`` recorded (see
``tests/data/make_golden_t83.py`` for what each record holds and how to regenerate it).

On CI the floating records are compared with tolerances that absorb another CPU's rounding (the optimizer's
Newton-Schulz runs in bfloat16, so the parameter change gets the widest one). ``FLASH_ANSR_GOLDEN_EXACT=1`` asks for
bit-equality instead, which is how a cut is checked on the machine that wrote the file.
"""
from __future__ import annotations

import importlib.util
import math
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
#: Relative tolerance on a parameter's change (sum and absolute sum) in the toleranced mode. The optimizer's
#: Newton-Schulz runs in bfloat16, so another CPU's rounding moves a change a little: three CI runs measured at most
#: 8e-4 relative, which this leaves about six times over.
DELTA_RTOL = 0.005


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


def _report_float_drift(drawn: dict[str, Any], stored: dict[str, Any]) -> None:
    """Warn (not fail) when this machine's stream rounds the stored batch's floating data differently: ``drawn``
    holds the same rows as drawn now. The stream record gates data generation; the message counts, per tensor, the
    64-bit values that differ, their differing bits, and the largest distance in units in the last place."""
    parts = []
    for key, value in stored.items():
        if not (isinstance(value, torch.Tensor) and value.dtype == torch.float64) or key not in drawn:
            continue
        current = drawn[key]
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


def _same_values(actual: Any, expected: Any, where: str) -> None:
    """Equal up to rounding: floating values at the stream record's tolerance (bit for bit in EXACT mode, NaN
    matching NaN), everything else exactly. A number written as text is compared as the number."""
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor), where
        assert actual.shape == expected.shape and actual.dtype == expected.dtype, where
        if not expected.is_floating_point():
            assert torch.equal(actual, expected), where
        elif EXACT:
            bits = {2: torch.int16, 4: torch.int32, 8: torch.int64}[expected.element_size()]
            assert torch.equal(actual.contiguous().view(bits), expected.contiguous().view(bits)), where
        else:
            torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9, equal_nan=True,
                                       msg=lambda message: f"{where}: {message}")
    elif isinstance(expected, dict):
        assert isinstance(actual, dict) and set(actual) == set(expected), where
        for key in expected:
            _same_values(actual[key], expected[key], f"{where}/{key}")
    elif isinstance(expected, (list, tuple)):
        assert isinstance(actual, (list, tuple)) and len(actual) == len(expected), where
        for index, (a, b) in enumerate(zip(actual, expected)):
            _same_values(a, b, f"{where}[{index}]")
    elif isinstance(expected, float) and isinstance(actual, float) and not EXACT:
        assert (math.isnan(actual) and math.isnan(expected)) or math.isclose(actual, expected, rel_tol=1e-9,
                                                                             abs_tol=1e-9), where
    elif isinstance(expected, str) and isinstance(actual, str) and actual != expected and not EXACT:
        try:
            a, b = float(actual), float(expected)
        except ValueError:
            raise AssertionError(f"{where}: {actual!r} != {expected!r}") from None
        assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9), (where, actual, expected)
    else:
        assert actual == expected or (isinstance(expected, float) and math.isnan(expected) and math.isnan(actual)), \
            (where, actual, expected)


class TestTrainStep:
    def test_the_stream_draws_the_stored_batch(self, golden: dict[str, Any],
                                               stream_run: tuple[dict[str, Any], dict[str, Any], str]) -> None:
        """The train record runs on the stored ``train_batch``; this ties that batch to the stream as it is drawn
        now, value by value. The stream record compares floating data by per-row moments, which a reordering inside
        a row (points, columns) leaves unchanged; this comparison does not."""
        _, first, _ = stream_run
        stored = {key: value for key, value in golden["train_batch"].items() if key not in kit.DROPPED_BATCH_KEYS}
        assert kit.train_indices(first) == golden["train_indices"]
        current = kit.train_rows(first)
        _report_float_drift(current, stored)
        assert set(current) == set(stored)
        for key, value in stored.items():
            _same_values(current[key], value, key)

    def test_one_step_is_unchanged(self, golden: dict[str, Any],
                                   stream_run: tuple[dict[str, Any], dict[str, Any], str]) -> None:
        """One optimizer step on the stored batch. Detection limit: the toleranced mode catches a learning rate
        changed by x1.01 (every change moves 1 %, twice the tolerance) but not 1e-3 added to one weight of the numeric
        embedding (the largest change then moves 4e-5 relative); EXACT mode catches both."""
        _, _, config_dir = stream_run
        stored = golden["train_batch"]
        record = kit.train_record(config_dir, {key: value for key, value in stored.items()
                                               if key not in kit.DROPPED_BATCH_KEYS})
        expected = golden["train"]
        assert set(record["logged"]) == set(expected["logged"])
        for key, value in record["logged"].items():
            _close(torch.tensor(value), torch.tensor(expected["logged"][key]), rtol=1e-5, atol=1e-7)
        current = {kit.RENAMED.get(name, name): change for name, change in record["delta"].items()}
        assert set(current) == set(expected["delta"]) - set(kit.DROPPED)
        # The step reaches every parameter: none is without a gradient, and each one (each output slice of a fused
        # projection) is above GRADIENT_FLOOR of the total, so a parameter no output reads, or one whose gradient is
        # zero in exact arithmetic, fails here.
        assert not record["no_grad"], record["no_grad"]
        total_norm = math.sqrt(sum(norm * norm for norm in record["grad"].values()))
        weak = {name: norm / total_norm for name, norm in record["grad"].items()
                if norm <= kit.GRADIENT_FLOOR * total_norm}
        assert not weak, weak
        outside: list[str] = []
        largest = (0.0, "")
        for name, (total, absolute) in current.items():
            golden_total, golden_absolute = expected["delta"][name]
            if EXACT:
                assert (total, absolute) == (golden_total, golden_absolute), name
                continue
            allowed = DELTA_RTOL * golden_absolute + 1e-9
            deviation = max(abs(absolute - golden_absolute), abs(total - golden_total)) / allowed
            largest = max(largest, (deviation, name))
            if deviation > 1.0:
                outside.append(f"{name}: {deviation:.2f} of the tolerance")
        assert not outside, outside
        if largest[0] > 0.0:
            warnings.warn(f"golden T8.3 train step: largest parameter-change deviation {largest[0]:.3f} of the "
                          f"tolerance ({largest[1]})", stacklevel=2)
