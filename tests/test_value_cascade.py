"""`RefineConfig.value_spans`: what happens to a value the model WROTE at a fittable site.

Under ``'freeze_then_free'`` the refiner runs a cascade: round one fits the placeholders with every written value
verbatim; round two is a duplicate of the expression the model wrote with the written values freed, fitted from ONE
start (round one's optimum, the written value) with no restarts after it; the typed thaw starts from whichever of the
two scores better. Both rounds stand in the pool and the ranking decides. The default, ``'refine'``, keeps today's
behaviour.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from simplipy import SimpliPyEngine

import flash_ansr.flash_ansr as harness
from flash_ansr.estimator_config import RefineConfig
from flash_ansr.inference import Candidate, CandidateLedger, FitResult, build_candidate_ledger
from flash_ansr.refine import (DEFAULT_VALUE_SPAN_POLICY, VALUE_SPAN_POLICIES, Refiner, refinement_slots,
                               written_value_sites)
from flash_ansr.results import deserialize_results_payload, serialize_results_payload
from flash_ansr.utils import pad_input_set

N_VARIABLES = 4


@pytest.fixture(scope="module")
def engine() -> SimpliPyEngine:
    return SimpliPyEngine.load('acj-4-llm_0.16', install=True)


def _payload(engine, expression, X, y, *, value_spans="freeze_then_free", typed_spans="freeze_then_free",
             typed_frozen=0, p0=None):
    from flash_ansr.scoring import resolve_ranking
    return {
        "simplipy_engine": engine, "X": X, "y": y.reshape(-1, 1), "n_variables": N_VARIABLES,
        "expression": list(expression), "raw_beam": [7, 8, 9], "beam": [7, 8, 9],
        "raw_beam_decoded": " ".join(expression), "log_prob": -1.0,
        "constant_count": sum(t == "<constant>" for t in expression), "p0": p0,
        "n_restarts": 4, "method": "curve_fit_lm", "p0_noise": "normal", "p0_noise_kwargs": None,
        "refine_scope": "fittable", "constant_ladder": None, "converge_error": "ignore",
        "numpy_errors": "ignore", "y_variance": float(np.var(y)),
        "ranking_weights": resolve_ranking("mdl", mdl_strength=1e-2).effective_weights,
        "complexity": None, "seed": 0,
        "typed_spans": typed_spans, "typed_frozen": typed_frozen, "value_spans": value_spans,
    }


def _data(f, lo=0.5, hi=3.0, n=96, seed=0):
    rng = np.random.default_rng(seed)
    X = pad_input_set(rng.uniform(lo, hi, size=(n, 1)), N_VARIABLES)
    return X, f(X[:, 0])


def _data2(f, lo=0.5, hi=3.0, n=96, seed=0):
    rng = np.random.default_rng(seed)
    X = pad_input_set(rng.uniform(lo, hi, size=(n, 2)), N_VARIABLES)
    return X, f(X[:, 0], X[:, 1])


def _values(row) -> list[float]:
    return np.asarray(row["fits"][0][0], dtype=float).ravel().tolist()


def _entry(engine, result) -> dict:
    stub = SimpleNamespace(simplipy_engine=engine, n_variables=N_VARIABLES, refiner_scope='fittable',
                           _count_constants=harness.FlashANSR._count_constants)
    return harness.FlashANSR._create_result_entry(stub, payload=result, input_dim=N_VARIABLES)


class TestPolicy:
    def test_the_default_keeps_todays_behaviour(self) -> None:
        assert DEFAULT_VALUE_SPAN_POLICY == 'refine'
        assert VALUE_SPAN_POLICIES == ('refine', 'freeze_then_free')
        assert RefineConfig().value_spans == 'refine'

    def test_config_accepts_the_cascade_and_round_trips(self) -> None:
        config = RefineConfig.from_mapping({'value_spans': 'freeze_then_free'})
        assert config.value_spans == 'freeze_then_free'
        assert RefineConfig.from_mapping(config.as_dict()) == config

    def test_config_refuses_an_unknown_policy(self) -> None:
        with pytest.raises(ValueError, match="value_spans must be one of"):
            RefineConfig(value_spans='freeze')

    @pytest.mark.parametrize("scope", ['placeholders', 'all'])
    def test_the_cascade_needs_the_fittable_scope(self, scope: str) -> None:
        with pytest.raises(ValueError, match="needs scope='fittable'"):
            RefineConfig(value_spans='freeze_then_free', scope=scope)


class TestWrittenValueSites:
    """The values a cascade freezes: fittable under 'fittable', kept under 'placeholders'."""

    @pytest.mark.parametrize("expression,sites", [
        (['*', '1/2', 'x1'], [(1, 0.5)]),
        (['+', '*', '1/2', 'x1', '<constant>'], [(2, 0.5)]),             # the placeholder is not a written value
        (['pow', '-', 'x1', '<constant>', '2'], []),                     # a typed exponent is not one either
        (['*', '1/2', 'pow', 'x1', '2'], [(1, 0.5)]),
        (['*', 'np.pi', 'x1'], [(1, float(np.pi))]),
    ])
    def test_sites(self, engine: SimpliPyEngine, expression: list[str], sites: list[tuple[int, float]]) -> None:
        assert written_value_sites(expression, engine) == sites

    def test_they_are_the_difference_of_the_two_scopes(self, engine: SimpliPyEngine) -> None:
        expression = ['+', '*', '1/2', 'x1', '*', '<constant>', 'pow', 'x1', '2']
        fittable = set(refinement_slots(expression, engine, 'fittable'))
        placeholders = set(refinement_slots(expression, engine, 'placeholders'))
        assert {index for index, _ in written_value_sites(expression, engine)} == fittable - placeholders


class TestCascade:
    def test_a_correct_value_stays_as_written_and_its_freed_duplicate_costs_more(self, engine: SimpliPyEngine) -> None:
        X, y = _data(lambda x: 0.5 * x + 1.3)
        result, warning = harness._refine_candidate_worker(_payload(engine, ['+', '*', '1/2', 'x1', '<constant>'], X, y))
        assert warning is None and result is not None
        assert result["value_frozen"] == 1 and result["value_thaw"] is None
        assert result["refine_scope"] == 'placeholders'
        assert np.asarray(result["fits"][0][0]).ravel() == pytest.approx([1.3], abs=1e-9)   # only the placeholder
        assert result["fvu"] < 1e-20
        freed = (result["thawed"] or [None])[0]
        assert freed is not None
        assert freed["value_thaw"] == "2" and freed["value_frozen"] == 0
        assert freed["refine_scope"] == 'fittable'
        assert freed["constants_emitted"] == pytest.approx([0.5, 1.3])    # seeded where written and at round one
        # on exact data the freed value stays exactly where it was written: the same candidate, the same score
        assert np.asarray(freed["fits"][0][0]).ravel() == pytest.approx([0.5, 1.3], abs=1e-12)
        assert freed["score"] == pytest.approx(result["score"])

    def test_noise_alone_does_not_free_a_correct_value(self, engine: SimpliPyEngine) -> None:
        """With noise the freed value moves off 1/2 and pays for its digits (about 55 bits) with a fit gain of under
        a bit: the ranking keeps the written value."""
        rng = np.random.default_rng(1)
        X, y = _data(lambda x: 0.5 * x + 1.3)
        y = y + rng.normal(0.0, 0.01, size=y.shape)
        result, _ = harness._refine_candidate_worker(_payload(engine, ['+', '*', '1/2', 'x1', '<constant>'], X, y))
        assert result is not None
        freed = (result["thawed"] or [None])[0]
        assert freed is not None
        assert freed["fvu"] < result["fvu"]                               # free, it fits the noise a little better
        assert result["score"] < freed["score"]                           # and loses on price

    def test_a_wrong_value_is_freed_where_the_data_pay_for_it(self, engine: SimpliPyEngine) -> None:
        X, y = _data(lambda x: 0.4871 * x + 1.3)
        result, _warning = harness._refine_candidate_worker(_payload(engine, ['+', '*', '1/2', 'x1', '<constant>'], X, y))
        assert result is not None and result["fvu"] > 1e-6
        freed = (result["thawed"] or [None])[0]
        assert freed is not None
        assert np.asarray(freed["fits"][0][0]).ravel() == pytest.approx([0.4871, 1.3], abs=1e-8)
        assert freed["score"] < result["score"]

    def test_round_two_is_one_seeded_start(self, engine: SimpliPyEngine, monkeypatch: pytest.MonkeyPatch) -> None:
        """'Start once from the written value': no restarts follow the seeded fit, even when it is poor."""
        calls: list[dict] = []
        fit = Refiner.fit

        def spy(self, *args, **kwargs):
            calls.append({'scope': kwargs.get('refine_scope'), 'n_restarts': kwargs.get('n_restarts'),
                          'seeded': kwargs.get('p0') is not None})
            return fit(self, *args, **kwargs)

        monkeypatch.setattr(Refiner, 'fit', spy)
        X, y = _data(lambda x: np.sin(3.1 * x) + 1.3)      # the written frequency 2 is far off: a poor seeded fit
        result, _warning = harness._refine_candidate_worker(
            _payload(engine, ['+', 'sin', '*', '2', 'x1', '<constant>'], X, y))
        assert result is not None
        assert [c for c in calls if c['scope'] == 'placeholders'] == [
            {'scope': 'placeholders', 'n_restarts': 4, 'seeded': False}]
        assert [c for c in calls if c['scope'] == 'fittable'] == [
            {'scope': 'fittable', 'n_restarts': 1, 'seeded': True}]

    def test_a_candidate_without_placeholders_is_evaluated_as_written(self, engine: SimpliPyEngine) -> None:
        X, y = _data(lambda x: 0.5 * x)
        result, _warning = harness._refine_candidate_worker(_payload(engine, ['*', '1/2', 'x1'], X, y))
        assert result is not None and result["value_frozen"] == 1
        assert np.asarray(result["fits"][0][0]).size == 0
        assert result["fvu"] < 1e-20
        freed = (result["thawed"] or [None])[0]
        assert freed is not None and freed["constants_emitted"] == pytest.approx([0.5])

    def test_without_written_values_the_cascade_changes_nothing(self, engine: SimpliPyEngine) -> None:
        X, y = _data(lambda x: 2.0 * x + 0.3)
        expression = ['+', '*', '<constant>', 'x1', '<constant>']
        cascade, _ = harness._refine_candidate_worker(_payload(engine, expression, X, y))
        plain, _ = harness._refine_candidate_worker(_payload(engine, expression, X, y, value_spans='refine'))
        assert cascade is not None and plain is not None
        for key in ('expression', 'fvu', 'score', 'mdl', 'value_frozen', 'value_thaw', 'refine_scope', 'thawed'):
            assert cascade[key] == plain[key], key
        assert np.asarray(cascade["fits"][0][0]) == pytest.approx(np.asarray(plain["fits"][0][0]))

    def test_with_the_default_policy_a_written_value_is_fitted_as_before(self, engine: SimpliPyEngine) -> None:
        X, y = _data(lambda x: 0.5 * x + 1.3)
        result, _ = harness._refine_candidate_worker(
            _payload(engine, ['+', '*', '1/2', 'x1', '<constant>'], X, y, value_spans='refine'))
        assert result is not None
        assert result["value_frozen"] == 0 and result["value_thaw"] is None and result["thawed"] is None
        assert len(result["fits"][0][0]) == 2

    def test_a_written_value_merged_into_a_fitted_constant_is_fitted_from_then_on(self, engine: SimpliPyEngine) -> None:
        """Round one's canonical form merges 1/2 * c into one constant: that constant holds a fitted value, so it is a
        slot of the row (not a number written into it), and the row still records the value its fit kept."""
        X, y = _data(lambda x: 0.65 * x)
        result, _ = harness._refine_candidate_worker(_payload(engine, ['*', '1/2', '*', '<constant>', 'x1'], X, y))
        assert result is not None
        assert result["expression"] == ['*', '<constant>', 'x1']
        assert _values(result) == pytest.approx([0.65], abs=1e-12)
        assert result["value_frozen"] == 1 and result["refine_scope"] == 'placeholders'
        freed = (result["thawed"] or [None])[0]
        assert freed is not None
        assert freed["value_thaw"] == "1"                                  # the 1/2 of the expression the model wrote
        # its canonical form merges 1/2 * c again: the same row as round one, and its seeds no longer line up with
        # its one slot, so it records none
        assert freed["expression"] == ['*', '<constant>', 'x1'] and freed["constants_emitted"] is None
        assert _values(freed) == pytest.approx([0.65], abs=1e-9)

    def test_round_two_frees_a_value_round_ones_canonical_form_re_spelled(self, engine: SimpliPyEngine) -> None:
        """The canonical form writes 1/2 * x1 as x1 / 2, so the written value is not a token of round one's row any
        more; round two starts from the expression the model wrote and still frees it."""
        X, y = _data2(lambda x1, x2: 0.6 * x1 + 3.0 * x2)
        expression = ['+', '*', '1/2', 'x1', '*', '<constant>', '*', '<constant>', 'x2']
        result, _ = harness._refine_candidate_worker(_payload(engine, expression, X, y))
        assert result is not None
        assert '1/2' not in result["expression"]                           # the premise: round one re-spelled it
        freed = (result["thawed"] or [None])[0]
        assert freed is not None and freed["value_thaw"] == "2"
        assert sorted(_values(freed)) == pytest.approx([0.6, 3.0], abs=1e-8)
        assert freed["score"] < result["score"]

    def test_a_round_one_without_a_valid_fit_falls_back_to_the_plain_fit(self, engine: SimpliPyEngine) -> None:
        # the written shift -3 puts log's argument below zero on every point (x in [0.5, 3)): round one has no fit,
        # while the plain fit, the shift free, finds the law
        X, y = _data(lambda x: np.log(x + 1.0) + 0.2)
        result, _ = harness._refine_candidate_worker(
            _payload(engine, ['+', 'log', '+', 'x1', '-3', '<constant>'], X, y))
        assert result is not None
        assert result["value_frozen"] == 0 and result["refine_scope"] == 'fittable'
        assert result["fvu"] < 1e-6


def _spy_thaw_parents(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    parents: list[dict] = []
    thaw = harness._thawed_variants

    def spy(payload, simplipy_engine, X, y, parent):
        parents.append({'refine_scope': parent.get('refine_scope'), 'value_thaw': parent.get('value_thaw')})
        return thaw(payload, simplipy_engine, X, y, parent)

    monkeypatch.setattr(harness, '_thawed_variants', spy)
    return parents


class TestTypedThawAfterTheCascade:
    def test_it_starts_from_round_one_when_round_one_scores_better(
            self, engine: SimpliPyEngine, monkeypatch: pytest.MonkeyPatch) -> None:
        parents = _spy_thaw_parents(monkeypatch)
        X, y = _data(lambda x: 0.5 * x ** 2)
        result, _ = harness._refine_candidate_worker(
            _payload(engine, ['*', '1/2', 'pow', 'x1', '2'], X, y, typed_frozen=1))
        assert result is not None
        assert parents == [{'refine_scope': 'placeholders', 'value_thaw': None}]
        rows = result["thawed"] or []
        freed = [r for r in rows if r["typed_thaw"] is None]
        thawed = [r for r in rows if r["typed_thaw"] is not None]
        assert len(freed) == 1 and len(thawed) == 1
        # on an exact law the freed coefficient stays at 1/2: a tie, and a tie makes round one the parent
        assert result["score"] <= freed[0]["score"]
        child = thawed[0]
        assert child["typed_thaw"] == "4" and child["value_thaw"] == "1"
        assert child["typed_frozen"] == 0 and child["value_frozen"] == 0
        assert child["constants_emitted"] == pytest.approx([0.5, 2.0])     # the written value and the exponent

    def test_it_starts_from_round_two_when_round_two_scores_better(
            self, engine: SimpliPyEngine, monkeypatch: pytest.MonkeyPatch) -> None:
        parents = _spy_thaw_parents(monkeypatch)
        X, y = _data(lambda x: 0.4871 * x ** 1.5)
        result, _ = harness._refine_candidate_worker(
            _payload(engine, ['*', '1/2', 'pow', 'x1', '2'], X, y, typed_frozen=1))
        assert result is not None
        assert parents == [{'refine_scope': 'fittable', 'value_thaw': '1'}]
        rows = result["thawed"] or []
        freed = next(r for r in rows if r["typed_thaw"] is None)
        child = next(r for r in rows if r["typed_thaw"] is not None)
        assert freed["score"] < result["score"]
        coefficient = float(np.asarray(freed["fits"][0][0]).ravel()[0])
        assert child["constants_emitted"] == pytest.approx([coefficient, 2.0])
        assert child["fvu"] < 1e-6                                          # thawed, the exponent reaches 1.5


class TestRowsDownstream:
    def test_a_round_one_row_rebuilds_under_its_own_scope(self, engine: SimpliPyEngine) -> None:
        """The result entry rebuilds the refiner from the serialized fits: under the job's scope ('fittable') round
        one's single fitted constant would not line up with the two slots that scope sees."""
        X, y = _data(lambda x: 0.5 * x + 1.3)
        result, _ = harness._refine_candidate_worker(_payload(engine, ['+', '*', '1/2', 'x1', '<constant>'], X, y))
        entry = _entry(engine, result)
        assert entry is not None
        assert entry["refiner"].refine_scope == 'placeholders' and entry["refine_scope"] == 'placeholders'
        assert entry["value_frozen"] == 1 and entry["value_thaw"] is None
        assert np.asarray(entry["refiner"].predict(X)).ravel() == pytest.approx(y, rel=1e-12)

    def test_a_round_one_row_survives_the_results_payload(self, engine: SimpliPyEngine) -> None:
        X, y = _data(lambda x: 0.5 * x + 1.3)
        result, _ = harness._refine_candidate_worker(_payload(engine, ['+', '*', '1/2', 'x1', '<constant>'], X, y))
        entry = _entry(engine, result)
        assert entry is not None
        restored = deserialize_results_payload(serialize_results_payload([entry]), simplipy_engine=engine,
                                               n_variables=N_VARIABLES, input_dim=N_VARIABLES)[0]
        assert restored["refiner"].valid_fit and restored["refiner"].refine_scope == 'placeholders'
        assert np.asarray(restored["refiner"].predict(X)).ravel() == pytest.approx(y, rel=1e-12)

    def test_the_labels_are_saved_and_a_result_saved_before_them_still_loads(self, tmp_path) -> None:
        import pickle
        from flash_ansr.scoring import resolve_ranking
        candidate = Candidate(
            raw_beam=[0], expression=["*", "<constant>", "x1"], slots=[1], expression_prefix=["*", "1.5", "x1"],
            expression_infix="1.5 * x1", skeleton_prefix=["*", "<constant>", "x1"], constants=[1.5],
            constants_emitted=None, log_prob=-1.0, score=1.0, fvu=0.5, n_nodes=3, mu=None, mdl=1000.0,
            constant_count=1, pruned_variant=False, pareto_rank=-1, rank=0, value_frozen=1)
        ledger = CandidateLedger(token_lists=[[0]], fvu=[0.5], log_prob=[-1.0], valid=[1], fit_status=[0],
                                 constants=[[1.5]], rank=[0], result_index=[0])
        result = FitResult(candidates=[candidate], ledger=ledger, generation_time=0.1, refinement_time=0.2,
                           ranking=resolve_ranking("mdl", mdl_strength=1e-2), n_variables=1)
        path = tmp_path / "result.pkl"
        result.save(path)
        assert FitResult.load(path).candidates[0].value_frozen == 1
        payload = pickle.loads(path.read_bytes())
        assert payload["format_version"] == 7
        for saved in payload["candidates"]:
            del saved["value_frozen"], saved["value_thaw"]
        payload["format_version"] = 6
        older = tmp_path / "older.pkl"
        older.write_bytes(pickle.dumps(payload))
        loaded = FitResult.load(older).candidates[0]
        assert loaded.value_frozen == 0 and loaded.value_thaw is None

    def test_the_ledger_keeps_both_rounds_of_one_beam(self) -> None:
        base = {"raw_beam": [7, 8, 9], "log_prob": -1.0, "fvu": 0.1, "fits": [(np.array([1.0]), None, 0.1)],
                "expression": ["*", "<constant>", "x1"], "spelling": None, "typed_thaw": None}
        results = [{**base, "value_frozen": 1, "value_thaw": None},
                   {**base, "value_frozen": 0, "value_thaw": "2", "fvu": 0.05}]
        ledger = build_candidate_ledger([[7, 8, 9]], [-1.0], results)
        assert len(ledger.fvu) == 2
