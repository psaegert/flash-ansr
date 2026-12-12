"""Error bars on x and y (owner 2026-12-05; design/T8.3_NOISE_AND_ERROR_BARS.md).

The encoder of a model built with ``encoder_error_bars`` reads, per point, ``[x, y, lower bars, upper bars]`` with NaN
where no bar is given; the stream emits the bars symbolic-data's structure x shape noise model simulated, and the
encoder sees the OBSERVED inputs when x was noised.
"""
import copy

import numpy as np
import pytest
import torch

from flash_ansr import FlashANSRModel, get_path
from flash_ansr.data import FlashANSRDataset
from flash_ansr.data.error_bars import assemble_data, bars_from_user, truncate_x_err
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.utils.config_io import load_config

sd_noise = pytest.importorskip("symbolic_data.noise")
if not hasattr(sd_noise, "apply_noise_full"):
    pytest.skip("needs symbolic-data with the structure x shape noise model", allow_module_level=True)

NOISE = {
    "p_clean": 0.0,
    "level": [1.0e-3, 0.1],
    "structure": {"weights": {"homoscedastic": 0.4, "proportional": 0.3, "power": 0.1, "input": 0.1, "random": 0.1},
                  "power_exponent": [0.25, 0.75], "input_slope": [-1.5, 1.5], "random_log_sd": [0.25, 1.0],
                  "p_composed": 0.25},
    "shape": {"weights": {"gaussian": 0.5, "uniform": 0.05, "laplace": 0.1, "student_t": 0.1, "cauchy": 0.05,
                          "skew_normal": 0.1, "asymmetric_laplace": 0.05, "lognormal": 0.05},
              "student_t_df": [1.5, 30.0], "skew_normal_alpha": [2.0, 10.0], "asymmetric_laplace_kappa": [0.3333, 3.0]},
    "x": {"p_instance": 1.0, "columns": {"mean": 0.999999, "concentration": 1.0e7}, "level": [0.05, 0.1],
          "level_log_sd": 0.0, "p_shared_model": 0.0},
    "error_bars": {"styles": {"all": 1.0}, "p_ragged": 0.5},
    "outliers": {"p_instance": 0.0, "rate": [0.01, 0.1], "magnitude": [3.0, 3.0]},
}


@pytest.fixture(scope="module")
def tokenizer() -> Tokenizer:
    return Tokenizer.from_config(load_config(get_path("configs", "v24-template", "tokenizer.yaml")))


def _source(noise):  # type: ignore[no-untyped-def]
    from symbolic_data import ProblemSource
    from symbolic_data.generative import LampleChartonCatalog

    catalog = LampleChartonCatalog.from_config({
        "type": "lample_charton", "simplipy_engine": "base",
        "sample_strategy": {"n_operator_distribution": "length_proportional", "min_operators": 1, "max_operators": 6,
                            "power": 1, "max_length": 21, "max_tries": 1, "independent_dimensions": True},
        "allow_nan": False, "simplify": True,
        "literal_prior": {"name": "normal", "kwargs": {"loc": 0, "scale": 5}},
        "support_sampler": {
            "support_prior": {"name": "uniform", "kwargs": {"low": 1, "high": 5, "min_value": 1, "max_value": 5}},
            "n_support_prior": {"name": "uniform", "kwargs": {"low": 12, "high": 16, "min_value": 12, "max_value": 16}},
        },
        "variables": ["x1", "x2", "x3"],
        "operator_weights": {"+": 10, "-": 10, "*": 10, "sin": 2},
    })
    catalog.skeletons = {("*", "<constant>", "x1"), ("+", "<constant>", "*", "<constant>", "x2")}
    catalog.skeleton_codes = catalog.compile_codes()
    return ProblemSource({"catalog": catalog, "sampling": {"n_support": "prior", "n_validation": 0, "noise": noise}})


def _batches(tokenizer, noise, steps=2, batch_size=8, seed=None, **kw):  # type: ignore[no-untyped-def]
    with FlashANSRDataset(source=_source(noise), tokenizer=tokenizer, padding="zero", target_dialect="tagged",
                          **kw) as dataset:
        for batch in dataset.iterate(steps=steps, batch_size=batch_size, seed=seed):
            yield dataset.collate(batch, device=torch.device("cpu"))


def test_user_bars_take_scalars_columns_points_and_lower_upper_pairs():
    n, d = 5, 2
    b = bars_from_user(0.1, None, n, d)
    assert b.shape == (n, d + 1, 2) and np.all(b[:, :d] == 0.1) and np.all(np.isnan(b[:, d]))
    b = bars_from_user([0.1, 0.2], (np.full(n, 0.3), np.full(n, 0.4)), n, d)
    assert np.all(b[:, 1] == 0.2) and np.all(b[:, d, 0] == 0.3) and np.all(b[:, d, 1] == 0.4)
    assert bars_from_user(None, None, n, d) is None
    with pytest.raises(ValueError, match="non-negative"):
        bars_from_user(None, -1.0, n, d)
    with pytest.raises(ValueError, match="expected"):
        bars_from_user(np.zeros((n, d + 1)), None, n, d)


def test_the_encoder_input_is_three_times_as_wide_and_bars_need_the_flag():
    x, y = torch.randn(2, 7, 3), torch.randn(2, 7, 1)
    assert assemble_data(x, y, None, error_bars=False).shape == (2, 7, 4)
    plain = assemble_data(x, y, None, error_bars=True)
    assert plain.shape == (2, 7, 12) and torch.isnan(plain[..., 4:]).all()
    err = torch.rand(2, 7, 4, 2)
    full = assemble_data(x, y, err, error_bars=True)
    assert torch.equal(full[..., 4:8], err[..., 0]) and torch.equal(full[..., 8:], err[..., 1])
    with pytest.raises(ValueError, match="encoder_error_bars"):
        assemble_data(x, y, err, error_bars=False)
    # all-NaN bars (an error-bar stream feeding a plain model) carry no statement and pass
    assert assemble_data(x, y, torch.full_like(err, float("nan")), error_bars=False).shape == (2, 7, 4)


def _model(error_bars: bool) -> FlashANSRModel:
    config = load_config(get_path("configs", "test", "model.yaml"))
    config["simplipy_engine"] = "acj-4-llm_0.16"
    config["encoder_error_bars"] = error_bars
    return FlashANSRModel.from_config(config).eval()


def test_the_model_reads_bars_and_tells_no_bar_from_a_zero_bar():
    model = _model(True)
    d = model.encoder_max_n_variables
    assert model.pre_encoder.input_size == 3 * d
    x = torch.randn(1, 9, d - 1, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    y = torch.randn(1, 9, 1, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        none = model._create_memory(assemble_data(x, y, None, error_bars=True))
        zero = model._create_memory(assemble_data(x, y, torch.zeros(1, 9, d, 2, dtype=torch.float64),
                                                  error_bars=True))
        with pytest.raises(ValueError, match="encoder_error_bars=True"):
            model._create_memory(assemble_data(x, y, None, error_bars=False))
    assert not torch.allclose(none, zero)
    # The flag defaults off: a config without it builds the old width.
    assert _model(False).pre_encoder.input_size == d


def test_the_stream_emits_bars_and_the_observed_inputs(tokenizer):
    seen_x_noise = seen_bars = 0
    for batch in _batches(tokenizer, NOISE, error_bars=True):
        err, x, mask = batch["err_tensors"], batch["x_tensors"], batch["data_attn_mask"]
        assert err.shape == (*x.shape[:2], x.shape[2] + 1, 2)
        for row in range(x.shape[0]):
            live = mask[row]
            e = err[row][live]
            assert torch.isnan(err[row][~live]).all(), "padding rows carry no bars"
            zero_cols = (x[row][live] == 0).all(dim=0)
            assert torch.isnan(e[:, :-1][:, zero_cols]).all(), "a zeroed (unused) column carries no bar"
            assert torch.isfinite(e[:, -1]).all() and (e[:, -1] >= 0).all(), "every y carries a bar (style all)"
            seen_bars += 1
            used = ~zero_cols
            if used.any() and torch.isfinite(e[:, :-1][:, used]).all():
                seen_x_noise += 1
    assert seen_bars > 0 and seen_x_noise > 0, "vacuous"


def test_the_observed_inputs_differ_from_the_clean_ones(tokenizer):
    clean = copy.deepcopy(NOISE)
    clean["x"] = {"p_instance": 0.0, "columns": {"mean": 0.5, "concentration": 1.0}, "level": [1.0e-3, 0.1],
                  "level_log_sd": 0.5, "p_shared_model": 0.5}
    # With x noise off the encoder reads exactly the support grid: every used value lies in [1, 5].
    for batch in _batches(tokenizer, clean, steps=1, seed=0, error_bars=True):
        x = batch["x_tensors"][batch["data_attn_mask"]]
        nz = x[x != 0]
        assert ((nz >= 1) & (nz <= 5)).all()
        assert torch.isnan(batch["err_tensors"][..., :-1, :]).all(), "no x noise, no x bars"
    moved = 0
    # Seeded: an unseeded batch of 8 moves no value past the bounds 3.5 % of the time (14 of 400 measured).
    for batch in _batches(tokenizer, NOISE, steps=1, seed=0, error_bars=True):
        x = batch["x_tensors"][batch["data_attn_mask"]]
        nz = x[x != 0]
        moved += int(((nz < 1) | (nz > 5)).sum())
    assert moved > 0, "x noise at level up to 0.1 should push some value past the support bounds"


def test_without_the_flag_the_stream_emits_no_bars(tokenizer):
    for batch in _batches(tokenizer, NOISE, steps=1):
        assert "err_tensors" not in batch


def test_user_bars_per_column_when_there_are_as_many_points_as_columns():
    bars = bars_from_user(np.array([0.1, 0.2, 0.3]), None, 3, 3)
    np.testing.assert_array_equal(bars[:, :3, 0], np.tile([0.1, 0.2, 0.3], (3, 1)))
    assert np.isnan(bars[:, 3]).all()
    np.testing.assert_array_equal(bars_from_user(None, np.array([1.0, 2.0, 3.0]), 3, 3)[:, 3, 1], [1.0, 2.0, 3.0])


def test_x_err_is_truncated_with_x():
    per_point = np.arange(20.0).reshape(4, 5)
    np.testing.assert_array_equal(truncate_x_err(per_point, 5, 3), per_point[:, :3])
    lo, hi = truncate_x_err((np.ones(5), 0.2), 5, 3)
    assert lo.shape == (3,) and hi == 0.2
    assert truncate_x_err(0.1, 5, 3) == 0.1 and truncate_x_err(per_point, 5, 5) is per_point
