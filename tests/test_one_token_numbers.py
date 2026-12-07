"""simplipy >= 0.15.2 writes every number as ONE token: ``* 4/9 x1``, ``pow x1 3/2``, ``+ x1 1/1.01``.

flash-ansr's side of that change (owner, 2026-12-06: "If a candidate turns out to have a fraction in it,
if it is refined, it should be refined as a single parameter"):

* every site that reads a number token reads a one-token fraction, exactly (nearest float, rounded once);
* a fitted ``c1 * x1 / c2`` whose canonical form folds to one fraction literal is refitted as ONE constant;
* the fraction counts as one constant wherever constants are counted;
* the constant ladder spells a rational as one token.
"""
from fractions import Fraction

import numpy as np
import pytest
from simplipy import SimpliPyEngine

from flash_ansr.convert_data import is_number
from flash_ansr.data.units import _fraction
from flash_ansr.flash_ansr import canonicalize_fitted
from flash_ansr.hybrid.bridge import julia_literal, literal_value as bridge_literal_value
from flash_ansr.refine import Refiner, literal_value, refinement_slots
from flash_ansr.scoring import _parses_as_float, count_constants, is_constant_token
from flash_ansr.spelling import ConstantLadderConfig, SpellingPricer, spelling_menu
from flash_ansr.utils.skeleton import fittable_slots, fraction_float, mask_literals_positional, numeral_value


@pytest.fixture(scope="module")
def engine() -> SimpliPyEngine:
    return SimpliPyEngine.load("acj-4-llm_0.15", install=True)


#: 1/1.001 is a fraction whose two-step reading ``float(1) / float(1.001)`` is one ulp off the nearest float.
OFF_BY_AN_ULP = ("1/1.001", float(Fraction(1) / Fraction("1.001")))


class TestTheReading:
    @pytest.mark.parametrize("token, value", [
        ("4/9", 4 / 9), ("-4/9", -4 / 9), ("3/2", 1.5), ("1/1.01", float(Fraction(100, 101))), OFF_BY_AN_ULP,
        ("0.3", 0.3), ("2", 2.0), ("-1.5e-3", -1.5e-3),
    ])
    def test_every_reader_reads_a_numeral_at_its_nearest_float(self, token: str, value: float) -> None:
        assert numeral_value(token) == value
        assert literal_value(token) == value
        assert bridge_literal_value(token) == value
        assert is_number(token)
        assert is_constant_token(token)
        assert _parses_as_float(token)

    def test_the_exact_reading_is_not_the_two_step_float_division(self) -> None:
        token, nearest = OFF_BY_AN_ULP
        assert float(1) / float(1.001) != nearest   # the premise: two roundings land an ulp away
        assert fraction_float("1", "1.001") == nearest
        assert _fraction(token) == Fraction(1000, 1001)

    @pytest.mark.parametrize("token", ["x1", "np.pi", "<constant>", "/", "pow", "1/x1", "a/b", "4/9/2"])
    def test_a_non_numeral_is_not_read_as_a_number(self, token: str) -> None:
        assert numeral_value(token) is None
        assert not is_number(token)
        if token == "np.pi":   # a special constant: not a numeral, but the bridge reads its value
            assert bridge_literal_value(token) == np.pi
        else:
            assert bridge_literal_value(token) is None

    def test_the_julia_literal_of_a_fraction_is_its_nearest_float(self) -> None:
        assert julia_literal("4/9") == repr(4 / 9)
        assert julia_literal("-4/9") == f"({4 / -9!r})"
        assert julia_literal(OFF_BY_AN_ULP[0]) == repr(OFF_BY_AN_ULP[1])

    def test_a_fraction_counts_as_one_constant(self) -> None:
        assert count_constants(["*", "4/9", "x1"]) == 1
        assert count_constants(["*", "4", "/", "x1", "9"]) == 2


class TestTheEngineShapes:
    """The shapes simplipy 0.15.2 writes, through flash-ansr's slot and mask paths."""

    def test_the_canon_folds_a_numeric_ratio_into_one_literal(self, engine: SimpliPyEngine) -> None:
        assert engine.simplify(["*", "4", "/", "x1", "9"]) == ["*", "4/9", "x1"]
        assert engine.simplify(["+", "x1", "/", "1", "1.01"]) == ["+", "x1", "1/1.01"]

    def test_a_fraction_coefficient_is_one_fittable_slot(self, engine: SimpliPyEngine) -> None:
        assert fittable_slots(engine, ["*", "4/9", "x1"]) == [True]
        assert fittable_slots(engine, ["*", "4/9", "np.pi"]) == [True]   # np.pi stays a symbol, not a slot
        assert refinement_slots(["*", "4/9", "x1"], engine, "fittable") == [1]

    def test_a_fraction_exponent_stays_structural(self, engine: SimpliPyEngine) -> None:
        assert fittable_slots(engine, ["pow", "x1", "3/2"]) == [False]
        assert refinement_slots(["pow", "x1", "3/2"], engine, "fittable") == []

    def test_masking_carries_the_exact_value(self, engine: SimpliPyEngine) -> None:
        skeleton, values = mask_literals_positional(engine, ["+", "x1", OFF_BY_AN_ULP[0]], keep_specials=True)
        assert skeleton == ["+", "x1", "<constant>"]
        assert values == [OFF_BY_AN_ULP[1]]


class TestOneParameter:
    def test_a_fitted_ratio_of_two_constants_is_refitted_as_one(self, engine: SimpliPyEngine) -> None:
        """``c1 * x1 / c2`` on y = 4/9 x1: the fit has two constants for one degree of freedom, the canon folds
        the fitted values to ``* 4/9 x1``, and the candidate comes out as ONE constant. Before, reading the
        fraction token with ``float()`` failed and the two-constant form was kept."""
        rng = np.random.default_rng(0)
        X = rng.uniform(1.0, 3.0, (64, 1))
        y = (4 / 9) * X[:, 0]
        expression = ["*", "<constant>", "/", "x1", "<constant>"]
        refiner = Refiner(simplipy_engine=engine, n_variables=1)
        refiner.fit(list(expression), X, y, n_restarts=4)
        assert refiner.valid_fit
        fitted, canonical, changed, same_slot_count = canonicalize_fitted(
            engine, refiner, expression, X, n_variables=1, refine_scope="fittable", y=y, n_restarts=4, seed=0)
        assert changed and not same_slot_count
        assert canonical == ["*", "<constant>", "x1"]
        values = np.asarray(fitted.all_constants_values[0][0], dtype=float).ravel()
        assert values.size == 1 and values[0] == pytest.approx(4 / 9, rel=1e-9)
        assert np.allclose(np.asarray(fitted.predict(X)).ravel(), y, rtol=1e-9)


class TestTheLadder:
    def test_a_rational_spelling_is_one_token(self) -> None:
        menu = spelling_menu(0.4444, ConstantLadderConfig(), tolerance=1e-3)
        rationals = [s for s in menu if s.kind == "rational"]
        assert rationals and all(len(s.tokens) == 1 and "/" in s.tokens[0] for s in rationals)
        assert ("4/9",) in [s.tokens for s in rationals]

    def test_one_token_and_split_spellings_price_the_same(self, engine: SimpliPyEngine) -> None:
        pricer = SpellingPricer(engine)
        assert pricer.price(("4/9",)) == pricer.price(("/", "4", "9"))
        assert pricer.price(("*", "4/9", "np.pi")) == pricer.price(("*", "/", "4", "9", "np.pi"))
