"""Absent inputs read as zeros, and missing input values (``encoder_absent_inputs`` / ``absent_inputs`` /
``missing_values``).

The rule: every input number reaches the encoder as all of its bits at +-1 when it is known, and as all of its bits at
0 when it is not. NaN is the one spelling of "not known" on the way there: an unused column, an absent error bar and a
missing value alike. Training and fit() must write the same thing, and the old encoding stays as it was.
"""
import numpy as np
import pytest
import torch

from flash_ansr import FlashANSR, SoftmaxSamplingConfig, get_path
from flash_ansr.data import FlashANSRDataset
from flash_ansr.data.error_bars import assemble_data
from flash_ansr.data.missing_values import draw_missing, encoder_view, validate_missing_values
from flash_ansr.flash_ansr import _candidate_rows
from flash_ansr.model.flash_ansr_model import FlashANSRModel
from flash_ansr.model.pre_encoder import IEEE754PreEncoder, float_to_ieee754_bits
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.inference import FitResult
from flash_ansr.refine import candidate_view, used_columns
from flash_ansr.scoring import order_rows, resolve_ranking, score_row, two_part_strength
from flash_ansr.tasks import _encoder_batch
from flash_ansr.utils.config_io import load_config

MISSING = {"p_instance": 1.0, "rate_min": 0.2, "rate_max": 0.4}


@pytest.fixture(scope="module")
def tokenizer() -> Tokenizer:
    return Tokenizer.from_config(load_config(get_path("configs", "v24-template", "tokenizer.yaml")))


def _source():  # type: ignore[no-untyped-def]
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
            "n_support_prior": {"name": "uniform", "kwargs": {"low": 24, "high": 32, "min_value": 24, "max_value": 32}},
        },
        "variables": ["x1", "x2", "x3"],
        "operator_weights": {"+": 10, "-": 10, "*": 10, "sin": 2},
    })
    # one used variable per law, so every instance has exactly one column the encoder is shown
    catalog.skeletons = {("*", "<constant>", "x1"), ("+", "<constant>", "*", "<constant>", "x2")}
    catalog.skeleton_codes = catalog.compile_codes()
    return ProblemSource({"catalog": catalog, "sampling": {"n_support": "prior", "n_validation": 0}})


def _batches(tokenizer, steps=2, batch_size=8, **kw):  # type: ignore[no-untyped-def]
    with FlashANSRDataset(source=_source(), tokenizer=tokenizer, padding="zero", target_dialect="tagged",
                          **kw) as dataset:
        for batch in dataset.iterate(steps=steps, batch_size=batch_size):
            yield dataset.collate(batch, device=torch.device("cpu")), dict(dataset.stream_counters)


def _model(absent: str, missing_values: bool = False) -> FlashANSRModel:
    """The suite's test model with the given encoding; ``missing_values`` marks it trained with missing values."""
    config = load_config(get_path("configs", "test", "model.yaml"))
    config["encoder_absent_inputs"] = absent
    config["trained_with_missing_values"] = missing_values
    torch.manual_seed(0)
    return FlashANSRModel.from_config(config)


# --- the encoding -------------------------------------------------------------------------------------------------

def test_a_number_is_all_zero_bits_when_not_known_and_zero_free_when_known():
    x = torch.tensor([[1.5, float("nan"), 0.0, -0.0, 1e-300, -7.25e12]], dtype=torch.float64)
    encoded = IEEE754PreEncoder(x.shape[-1], bits=64, absent_as_zero=True)(x)
    assert torch.equal(encoded[0, 1], torch.zeros(64, dtype=encoded.dtype)), "NaN -> 64 zeros"
    known = encoded[0, [0, 2, 3, 4, 5]]
    assert bool((known.abs() == 1).all()), "a known number, 0.0 included, keeps every bit at +-1"


def test_the_old_encoding_is_unchanged():
    x = torch.tensor([[1.5, float("nan"), 0.0, -3.0]], dtype=torch.float64)
    old = IEEE754PreEncoder(x.shape[-1], bits=64)(x)
    assert torch.equal(old, (float_to_ieee754_bits(x, 64) - 0.5) * 2), "legacy keeps NaN's bit pattern"
    assert bool((old.abs() == 1).all())
    model = _model("nan_bits")
    assert model.encoder_absent_inputs == "nan_bits" and not model.pre_encoder.absent_as_zero
    config = load_config(get_path("configs", "test", "model.yaml"))
    config.pop("encoder_absent_inputs")
    assert FlashANSRModel.from_config(config).encoder_absent_inputs == "nan_bits", \
        "a config without the key (every checkpoint before it) builds the old encoding"
    with pytest.raises(ValueError, match="encoder_absent_inputs"):
        _model("zeros")


def test_training_noise_leaves_absent_inputs_at_exactly_zero():
    model = _model("zero").train()
    captured: list[torch.Tensor] = []
    model.encoder.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach().clone()))
    d = model.encoder_max_n_variables
    x = torch.randn(2, 7, d, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    x[:, :, 3:-1] = float("nan")   # unused columns
    x[0, 2, 1] = float("nan")      # a missing value
    model._create_memory(x)
    flat = captured[-1].view(2, 7, d, -1)
    absent = torch.isnan(x)
    assert bool((flat[absent] == 0).all()), "no noise on an absent input"
    assert bool((flat[~absent] != 0).all()) and not torch.equal(flat[~absent].abs(), torch.ones_like(flat[~absent])), \
        "known inputs still get their noise"


# --- the prior ----------------------------------------------------------------------------------------------------

def test_the_prior_is_pinned_and_bounded():
    assert validate_missing_values(None) is None
    assert validate_missing_values(dict(MISSING)) == MISSING
    with pytest.raises(ValueError, match="exactly"):
        validate_missing_values({"p_instance": 0.25, "rate_min": 0.01})
    with pytest.raises(ValueError, match="probability"):
        validate_missing_values({**MISSING, "p_instance": 1.5})
    with pytest.raises(ValueError, match="rate_min"):
        validate_missing_values({**MISSING, "rate_min": 0.3, "rate_max": 0.2})
    with pytest.raises(ValueError, match="rate_min"):
        validate_missing_values({**MISSING, "rate_max": 0.6})


def test_draws_touch_only_visible_columns_and_follow_the_rate():
    rng = np.random.default_rng(0)
    cfg = {"p_instance": 0.25, "rate_min": 0.01, "rate_max": 0.4}
    n_draws, hit, rates = 4000, 0, []
    for _ in range(n_draws):
        mask = draw_missing(200, 6, [0, 2, 3], rng, cfg)
        if mask is None:
            continue
        hit += 1
        assert mask.shape == (200, 6) and not mask[:, [1, 4, 5]].any(), "only visible columns go missing"
        rates.append(mask[:, [0, 2, 3]].mean())
    assert abs(hit / n_draws - 0.25) < 0.03
    # E[r_c] = r, r log-uniform on [0.01, 0.4]: E[r] = (0.4 - 0.01) / ln 40 ~ 0.106
    assert abs(float(np.mean(rates)) - 0.106) < 0.01
    assert draw_missing(10, 3, [], rng, {**cfg, "p_instance": 1.0}) is None
    assert all(draw_missing(10, 3, [0], rng, {**cfg, "p_instance": 0.0}) is None for _ in range(100))


def test_the_encoder_view_hides_whole_numbers_with_their_bars_and_never_y():
    x = np.arange(12, dtype=float).reshape(4, 3) + 1.0
    bars = np.full((4, 4, 2), 0.5)
    missing = np.zeros((4, 3), dtype=bool)
    missing[1, 0] = True
    view, view_bars = encoder_view(x, bars, [0, 2], missing)
    assert np.isnan(view[:, 1]).all(), "a column the encoder is not shown is NaN"
    assert np.isnan(view[1, 0]) and np.isnan(view_bars[1, 0]).all(), "a missing value goes with its bars"
    assert np.isfinite(view_bars[:, 3]).all(), "y's bars are never touched"
    assert np.isfinite(view[[0, 2, 3], 0]).all() and np.isfinite(view[:, 2]).all()
    assert np.isfinite(x).all() and np.isfinite(bars).all(), "the inputs are not changed"


# --- the stream ---------------------------------------------------------------------------------------------------

def test_the_dataset_refuses_inconsistent_settings(tokenizer):
    with pytest.raises(ValueError, match="absent_inputs"):
        FlashANSRDataset(source=_source(), tokenizer=tokenizer, padding="zero", absent_inputs="zeros")
    with pytest.raises(ValueError, match="padding='zero'"):
        FlashANSRDataset(source=_source(), tokenizer=tokenizer, padding="random", absent_inputs="zero")
    with pytest.raises(ValueError, match="requires absent_inputs='zero'"):
        FlashANSRDataset(source=_source(), tokenizer=tokenizer, padding="zero", missing_values=dict(MISSING))


def test_the_old_stream_writes_unused_columns_as_zeros(tokenizer):
    for batch, _ in _batches(tokenizer, steps=1):
        x = batch["x_tensors"][batch["data_attn_mask"]]
        assert bool(torch.isfinite(x).all()) and bool((x == 0).any())


def test_the_stream_writes_every_unknown_input_as_nan(tokenizer):
    seen = 0
    for batch, _ in _batches(tokenizer, absent_inputs="zero"):
        x, mask, y = batch["x_tensors"], batch["data_attn_mask"], batch["y_tensors"]
        for row in range(x.shape[0]):
            live = x[row][mask[row]]
            shown = torch.isfinite(live).all(dim=0)
            assert int(shown.sum()) == 1, "the law's one column is shown in full"
            assert bool(torch.isnan(live[:, ~shown]).all()), "every other column is NaN, past the catalog's too"
            assert bool(torch.isfinite(y[row][mask[row]]).all())
            seen += 1
        pre = _model("zero").pre_encoder(x)
        per_number = (pre == 0).sum(dim=-1)
        assert bool(((per_number == 0) | (per_number == pre.shape[-1])).all()), "a number is all-zero or zero-free"
    assert seen > 0


def test_missing_values_reach_the_encoder_as_whole_absent_numbers(tokenizer):
    holes = 0
    counters: dict = {}
    for batch, counters in _batches(tokenizer, absent_inputs="zero", missing_values=dict(MISSING)):
        x, mask, y = batch["x_tensors"], batch["data_attn_mask"], batch["y_tensors"]
        for row in range(x.shape[0]):
            live = x[row][mask[row]]
            column_seen = torch.isfinite(live).any(dim=0)
            assert int(column_seen.sum()) <= 1
            holes += int(torch.isnan(live[:, column_seen]).sum())
            assert bool(torch.isfinite(y[row][mask[row]]).all()), "y is never missing"
    assert holes > 0, "vacuous: p_instance 1 at rate >= 0.2 must leave holes"
    assert counters.get("n_missing_instances", 0) > 0 and counters.get("n_missing_values", 0) >= holes


# --- inference ----------------------------------------------------------------------------------------------------

def _estimator(absent: str, missing_values: bool = False) -> FlashANSR:
    from simplipy import SimpliPyEngine
    tokenizer = Tokenizer.from_config(get_path("configs", "test", "tokenizer.yaml"))
    return FlashANSR(simplipy_engine=SimpliPyEngine.load("base", install=True),
                     flash_ansr_model=_model(absent, missing_values).eval(),
                     tokenizer=tokenizer, generation_config=SoftmaxSamplingConfig(draws=4, emission='constants'),
                     refine={'n_restarts': 1}, compute={'workers': 0}, model_directory=None)


def _spy_encoder_input(nsr: FlashANSR) -> list[torch.Tensor]:
    seen: list[torch.Tensor] = []
    original = nsr.flash_ansr_model._create_memory

    def spy(data, *args, **kwargs):  # type: ignore[no-untyped-def]
        seen.append(data.detach().cpu().clone())
        return original(data, *args, **kwargs)

    nsr.flash_ansr_model._create_memory = spy  # type: ignore[method-assign]
    return seen


def test_fit_shows_the_encoder_what_training_shows_it():
    nsr = _estimator("zero", missing_values=True)
    seen = _spy_encoder_input(nsr)
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 5, size=(20, 2))
    y = X[:, 0] * 2.0 + X[:, 1]
    X[3, 1] = np.nan     # a missing value
    y[7] = np.nan        # a row without y
    with pytest.warns(RuntimeWarning, match="non-finite"):
        nsr.generate(X, y)
    width = nsr.n_variables
    x_full = np.zeros((20, width))
    x_full[:, :2] = X
    expected_x, _ = encoder_view(x_full, None, [0, 1], np.isnan(x_full))
    keep = np.isfinite(y)
    expected = assemble_data(torch.as_tensor(expected_x[keep]), torch.as_tensor(y[keep]).reshape(-1, 1), None,
                             error_bars=False)
    _same(seen[0].reshape(expected.shape), expected)
    # the task verbs pack the encoder input the same way
    task_input, _ = _encoder_batch(X[keep], y[keep], width, "cpu", absent_inputs="zero")
    _same(task_input[0], expected)


def _same(got: torch.Tensor, expected: torch.Tensor) -> None:
    assert torch.equal(torch.isnan(got), torch.isnan(expected)), "the same inputs are absent"
    assert torch.equal(got[~torch.isnan(got)], expected[~torch.isnan(expected)]), "and the rest is equal"


def _with(value: float):  # type: ignore[no-untyped-def]
    X = np.random.default_rng(0).uniform(1, 5, size=(12, 2))
    y = X[:, 0] + X[:, 1]
    X[2, 0] = value
    return X, y


@pytest.mark.parametrize("absent, missing_values", [("nan_bits", False), ("zero", False), ("zero", True)])
def test_fit_refuses_inf_from_every_model(absent, missing_values):
    with pytest.raises(ValueError, match="infinite values in 1 row"):
        _estimator(absent, missing_values).generate(*_with(np.inf))


@pytest.mark.parametrize("absent", ["nan_bits", "zero"])
def test_fit_refuses_nan_from_a_model_not_trained_with_missing_values(absent):
    # The old encoding (A) and the zero encoding trained on complete data only (B): neither encoder has been shown a
    # missing value. The message names the cause and both remedies.
    nsr = _estimator(absent)
    with pytest.raises(ValueError, match="not trained with missing values") as error:
        nsr.generate(*_with(np.nan))
    assert "Drop the incomplete rows or impute the missing values" in str(error.value)
    assert not nsr.accepts_missing_values


def test_fit_takes_nan_from_a_model_trained_with_missing_values():
    nsr = _estimator("zero", missing_values=True)
    assert nsr.accepts_missing_values
    nsr.generate(*_with(np.nan))


def test_a_zero_model_without_missing_values_still_shows_unused_columns_as_absent():
    # The refusal is about NaN in X; on complete data a zero-encoding model reads the columns past the problem's own
    # as absent (all-zero bits), as in its training, whether or not it was trained with missing values.
    for missing_values in (False, True):
        nsr = _estimator("zero", missing_values)
        seen = _spy_encoder_input(nsr)
        X, y = _with(3.0)
        nsr.generate(X, y)
        x_seen = seen[0].reshape(len(y), -1)[:, :nsr.n_variables + 1]
        assert torch.isfinite(x_seen[:, :2]).all() and torch.isnan(x_seen[:, 2:-1]).all()


def test_a_candidate_is_fitted_on_the_rows_its_own_variables_have():
    X = np.array([[1.0, 2.0], [np.nan, 3.0], [4.0, np.nan], [5.0, 6.0]])
    y = np.array([[1.0], [2.0], [3.0], [10.0]])
    assert used_columns(["*", "<constant>", "x1"]) == {0}
    assert used_columns(["+", "x1", "x12"]) == {0, 11}
    Xa, ya = candidate_view(["*", "<constant>", "x1"], X, y)
    np.testing.assert_array_equal(Xa, [[1.0, 2.0], [4.0, 0.0], [5.0, 6.0]])
    np.testing.assert_array_equal(ya, [[1.0], [3.0], [10.0]])
    Xb, _ = candidate_view(["+", "x1", "x2"], X, y)
    np.testing.assert_array_equal(Xb, [[1.0, 2.0], [5.0, 6.0]])
    complete = np.ones((3, 2))
    assert candidate_view(["x1"], complete, y[:3])[0] is complete, "complete data passes through"
    X2, y2, payload = _candidate_rows({"expression": ["*", "<constant>", "x1"], "y_variance": float(np.var(y))}, X, y)
    assert payload["y_variance"] == pytest.approx(np.var([1.0, 3.0, 10.0])), "FVU on the candidate's own rows"
    assert len(X2) == len(y2) == 3
    assert payload["n_rows"] == 3 and payload["coverage"] == 0.75
    assert payload["variance_ratio"] == pytest.approx(np.var([1.0, 3.0, 10.0]) / np.var(y))
    _, _, full = _candidate_rows({"expression": ["x2"], "y_variance": 7.0}, X[[0, 1, 3]], y[[0, 1, 3]])
    assert full["y_variance"] == 7.0 and full["coverage"] == 1.0, "every row present: the fit-wide variance, untouched"


def _oracle(law: list[str]) -> FlashANSR:
    from simplipy import SimpliPyEngine
    from flash_ansr import OracleConfig
    return FlashANSR(simplipy_engine=SimpliPyEngine.load("base", install=True), flash_ansr_model=_model("zero", missing_values=True).eval(),
                     tokenizer=Tokenizer.from_config(get_path("configs", "test", "tokenizer.yaml")),
                     generation_config=OracleConfig(expression=law), refine={"n_restarts": 4},
                     compute={"workers": 0}, model_directory=None)


def _holes():  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(0)
    X = rng.uniform(-3, 3, size=(64, 2))
    y = 2.5 * X[:, 0] ** 2 + np.sin(X[:, 1])
    X[[2, 5, 9, 30], 1] = np.nan
    return X, y


def test_fit_with_missing_values_recovers_the_law_on_the_complete_rows():
    X, y = _holes()
    nsr = _oracle(["+", "*", "2.5", "pow", "x1", "2", "sin", "x2"])
    result = nsr.fit(X, y, seed=0)
    assert result.candidates and min(c.fvu for c in result.candidates) < 1e-12
    prediction = np.asarray(nsr.predict(X)).reshape(-1)
    holes = np.isnan(X[:, 1])
    assert np.isnan(prediction[holes]).all() and np.isfinite(prediction[~holes]).all(), \
        "no prediction where an input the law reads is missing"


def test_a_candidate_that_does_not_read_the_holes_is_fitted_and_scored_on_every_row():
    X, y = _holes()
    result = _oracle(["*", "2.5", "pow", "x1", "2"]).fit(X, y, seed=0)
    x1 = X[:, 0] ** 2
    c = float(np.sum(x1 * y) / np.sum(x1 * x1))          # least squares over ALL 64 rows
    fvu = float(np.mean((y - c * x1) ** 2) / np.var(y))
    assert result.candidates
    assert min(cand.fvu for cand in result.candidates) == pytest.approx(fvu, rel=1e-6)


def test_nan_never_reaches_an_expression_at_prediction(monkeypatch):
    import flash_ansr.inference as inference
    X, y = _holes()
    nsr = _oracle(["+", "*", "2.5", "pow", "x1", "2", "sin", "x2"])
    result = nsr.fit(X, y, seed=0)
    engine = nsr.simplipy_engine
    original = engine.code_to_lambda
    calls: list[int] = []

    def guarded(code):  # type: ignore[no-untyped-def]
        fn = original(code)

        def checked(*args):  # type: ignore[no-untyped-def]
            calls.append(len(args))
            assert not any(np.isnan(np.asarray(a, dtype=float)).any() for a in args), "NaN reached the expression"
            return fn(*args)
        return checked

    monkeypatch.setattr(inference, "_LAMBDA_CACHE", {})
    monkeypatch.setattr(engine, "code_to_lambda", guarded)
    holes = np.isnan(X[:, 1])
    for prediction in (nsr.predict(X), result.predict(X)):
        prediction = np.asarray(prediction).reshape(-1)
        assert np.isnan(prediction[holes]).all() and np.isfinite(prediction[~holes]).all()
        np.testing.assert_allclose(prediction[~holes], np.asarray(result.predict(X[~holes])).reshape(-1))
    assert calls, "vacuous: the guarded expression was never called"
    # an expression that does not read the holey column predicts every row
    one = _oracle(["*", "2.5", "pow", "x1", "2"])
    assert np.isfinite(np.asarray(one.fit(X, y, seed=0).predict(X))).all()


# --- ranking with missing values: one two-part code over all rows ----------------------------------------------------

A_LAW = ["+", "*", "1.0", "x1", "*", "0.1", "x2"]   # reads x1 and x2
B_LAW = ["*", "1.0", "x1"]                          # reads x1 only


def _partial_rows():  # type: ignore[no-untyped-def]
    """100 rows; x2 missing on 40, x1 on 10 of those: A has 60 rows, B has 90. A fits its rows far better."""
    rng = np.random.default_rng(1)
    x1, w, v = rng.normal(size=(3, 100))
    y = x1 + 0.1 * w + 0.05 * v
    X = np.stack([x1, w], axis=1)
    X[:40, 1] = np.nan
    X[:10, 0] = np.nan
    return X, y


def _row(name: str, expression: list[str], fvu: float, coverage: float) -> dict:
    return {"name": name, "expression": expression, "fvu": fvu, "coverage": coverage, "fvu_all": fvu, "mdl": 9000.0,
            "constant_count": 0, "log_prob": None, "score": 0.0, "pareto_rank": -1}


def test_the_ranking_codes_every_row_and_a_front_reads_the_same_fit():
    # 100 rows; A reads x1 and x2 and predicts 60 of them at FVU 0.01, B reads x1 and predicts 90 at FVU 0.02
    rows = [_row("A", ["+", "x1", "x2"], 0.01, 0.6), _row("B", ["x1"], 0.02, 0.9)]
    ordered = order_rows([dict(r) for r in rows], resolve_ranking("mdl"), n_points=100)
    assert [r["name"] for r in ordered] == ["B", "A"]
    bits = two_part_strength(100) * 9.0
    score = {r["name"]: r["score"] for r in ordered}
    assert score["A"] == pytest.approx(0.6 * np.log10(0.01) + bits) and score["B"] == pytest.approx(0.9 * np.log10(0.02) + bits)
    own_rows_only = [{k: v for k, v in r.items() if k not in ("coverage", "fvu_all")} for r in rows]
    assert [r["name"] for r in order_rows(own_rows_only, resolve_ranking("mdl"), n_points=100)] == ["A", "B"], \
        "vacuous: ranked on their own rows, A would come first"
    front = order_rows([dict(r) for r in rows], resolve_ranking("pareto"), n_points=100)
    assert {r["name"]: r["pareto_rank"] for r in front} == {"B": 0, "A": 1}, "B is shorter AND fits better once coded"


def test_complete_data_is_scored_from_fvu_alone():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(64, 2))
    y = X[:, 0] + 0.1 * X[:, 1] + 0.05 * rng.normal(size=64)
    result = _oracle(A_LAW).fit(X, y, seed=0)
    weights = result.ranking.weights_for(result.n_points)
    assert result.candidates
    for c in result.candidates:
        assert (c.n_rows, c.coverage, c.fvu_all) == (64, 1.0, c.fvu)
        before = score_row({"fvu": c.fvu, "expression": c.expression, "constant_count": c.constant_count,
                            "log_prob": c.log_prob, "mdl": c.mdl}, weights)
        assert c.score == before, "bit for bit the score a row without coverage gets"
    assert [c.score for c in result.rerank().candidates] == [c.score for c in result.candidates]


def test_each_candidate_counts_its_own_present_rows():
    X, y = _partial_rows()
    for law, used in ((A_LAW, [0, 1]), (B_LAW, [0])):
        result = _oracle(law).fit(X, y, seed=0)
        own = int((~np.isnan(X[:, used]).any(axis=1)).sum())
        assert result.n_points == 100 and result.candidates
        for c in result.candidates:
            assert c.n_rows == own and c.coverage == own / 100
        fitted = [i for i, status in enumerate(result.ledger.fit_status) if status == 0]
        assert fitted and all(result.ledger.coverage[i] == own / 100 for i in fitted)


def test_a_candidate_gains_nothing_by_predicting_fewer_rows():
    X, y = _partial_rows()
    a = _oracle(A_LAW).fit(X, y, seed=0).best
    b = _oracle(B_LAW).fit(X, y, seed=0).best
    assert a is not None and b is not None
    assert a.fvu < b.fvu / 2, "vacuous: on its own rows A must fit clearly better"
    assert b.score < a.score, "coded on all 100 rows, B is the shorter description"
    for c in (a, b):
        assert c.score == pytest.approx(c.coverage * np.log10(c.fvu_all) + two_part_strength(100) * c.mdl / 1000.0)


def test_coverage_is_shown_saved_and_reranked(tmp_path):
    import pickle
    X, y = _partial_rows()
    result = _oracle(A_LAW).fit(X, y, seed=0)
    frame = result.to_dataframe()
    columns = list(frame.columns)
    assert columns[columns.index("fvu") + 1] == "coverage" and (frame["coverage"] == 0.6).all()
    path = tmp_path / "result.pkl"
    result.save(path)
    loaded = FitResult.load(path)
    keep = [(c.n_rows, c.coverage, c.fvu_all, c.score) for c in result.candidates]
    assert [(c.n_rows, c.coverage, c.fvu_all, c.score) for c in loaded.candidates] == keep
    assert [c.score for c in loaded.rerank().candidates] == [c.score for c in result.candidates]
    payload = pickle.load(open(path, "rb"))
    payload["format_version"] = 4
    stale = tmp_path / "stale.pkl"
    pickle.dump(payload, open(stale, "wb"))
    with pytest.raises(ValueError, match="Re-run the fit"):
        FitResult.load(stale)
