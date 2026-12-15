"""The exact constants format (``uint_frac_exact``, flash_ansr.utils.numerals).

A structural number is written as its value at any size; a fittable number is written as its value iff SimpliPy's
own ``number_form`` keeps it exact at the digit budget 3, and is ``<constant>`` otherwise. Integers above 100 continue
with digit tokens, integers from 10**6 on end in ``<e> k``, and a negative value is the grammar's ``neg``.
"""
import copy
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from simplipy import SimpliPyEngine
from simplipy.masking import Role
from symbolic_data.token_ops import tagged_canonical

from test_task_blocks import _source

from flash_ansr import FlashANSRDataset, get_path
from flash_ansr.data.serialization import MASKED_CONSTANT_TOKEN, serialize_numeral_tokens
from flash_ansr.data.streaming import NUMBER_VALUE_COUNTER_KEYS, target_numerals
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.utils import numerals
from flash_ansr.utils.config_io import load_config
from flash_ansr.utils.skeleton import literal_numerals, mask_literals_positional


def _exact_tokenizer_config() -> dict:
    """The test vocabulary with the exact format's digit and ``<e>`` tokens."""
    config = copy.deepcopy(load_config(get_path("configs", "test", "tokenizer.yaml")))
    config["constants_format"] = numerals.EXACT_FORMAT
    config["special_tokens"] = [*config["special_tokens"], *numerals.DIGIT_TOKENS, numerals.EXPONENT_TOKEN]
    return config


@pytest.fixture(scope="module")
def exact_tokenizer() -> Tokenizer:
    return Tokenizer.from_config(_exact_tokenizer_config())


@pytest.fixture(scope="module")
def engine() -> SimpliPyEngine:
    return SimpliPyEngine.load("acj-4-llm_0.16", install=True)


def _read(tokens: list) -> Fraction | None:
    """The value a spelled number states, sign included."""
    realized = numerals.realize_numbers(tokens)
    if realized is None:
        return None
    if realized[0] == numerals.NEG_TOKEN:
        assert len(realized) == 2
        return -numerals.numeral_fraction(realized[1])
    assert len(realized) == 1
    return numerals.numeral_fraction(realized[0])


class TestSpelling:
    @pytest.mark.parametrize("value, tokens", [
        (Fraction(0), "<0>"),
        (Fraction(100), "<100>"),
        (Fraction(101), "<10> _1"),
        (Fraction(128), "<12> _8"),
        (Fraction(4096), "<40> _9 _6"),
        (Fraction(999_999), "<99> _9 _9 _9 _9"),
        (Fraction(10 ** 6), "<1> <e> <6>"),
        (Fraction(1_234_567), "<12> _3 _4 _5 _6 _7 <e> <0>"),
        (Fraction(10 ** 23), "<1> <e> <23>"),
        (Fraction(25 * 10 ** 306), "<25> <e> <30> _6"),
        (Fraction(1, 1000), "<frac> <1> <10> _0 _0"),
        (Fraction(39, 10_000), "<frac> <39> <10> _0 _0 _0"),
        (Fraction(39, 100_000), "<frac> <39> <10> _0 _0 _0 _0"),
        (Fraction(1, 10 ** 30), "<frac> <1> <1> <e> <30>"),
        (Fraction(700_000, 3), "<frac> <70> _0 _0 _0 _0 <3>"),
        (Fraction(81, 256), "<frac> <81> <25> _6"),
        (Fraction(3, 2), "<frac> <3> <2>"),
        (Fraction(-2), "neg <2>"),
        (Fraction(-4, 3), "neg <frac> <4> <3>"),
        (Fraction(-1, 7 * 10 ** 6), "neg <frac> <1> <7> <e> <6>"),
    ])
    def test_a_value_is_spelled_and_read_back(self, value: Fraction, tokens: str) -> None:
        assert numerals.spell_value_exact(value) == tokens.split()
        assert _read(tokens.split()) == value

    def test_every_integer_and_fraction_reads_back(self) -> None:
        rng = np.random.default_rng(0)
        integers = [*range(0, 20_001), *(int(10 ** e * m) for e in range(0, 40) for m in (1, 3, 17, 999, 1001))]
        integers += [int(v) for v in rng.integers(1, 2 ** 62, size=2_000)]
        for n in integers:
            assert _read(numerals.spell_value_exact(Fraction(n))) == n
        for _ in range(5_000):
            p, q = (int(v) for v in rng.integers(1, 10 ** int(rng.integers(1, 18)), size=2))
            value = Fraction(p, q) * Fraction(10) ** int(rng.integers(-30, 30))
            assert _read(numerals.spell_value_exact(value)) == value
            assert _read(numerals.spell_value_exact(-value)) == -value

    @pytest.mark.parametrize("tokens", [
        "<1> _2",                     # a continuation after a one-digit token
        "<100> _1",                   # ... after <100>
        "<10> _0",                    # 100 is <100>
        "_3",                         # a digit that continues nothing
        "<e>",                        # an exponent that follows nothing
        "<1> <e> <5>",                # 10**5 is below the switch: <10> _0 _0 _0 _0
        "<10> _0 _0 _0 _0 _0",        # 10**6 is <1> <e> <6>
        "<10> <e> <6>",               # a mantissa with a trailing zero
        "<12> _3 _4 _5 _6 _7",        # 1234567 ends in <e> <0>
        "<1> <e> <40> _1",            # a power beyond any float64 numeral
        "<frac> <2> <4>",             # not in lowest terms
        "<frac> <3> <1>",             # a denominator of 1
        "<frac> <0> <3>",             # zero as a fraction
        "<frac> <3>",                 # a fraction without its denominator
    ])
    def test_a_spelling_training_never_writes_is_no_number(self, tokens: str) -> None:
        assert numerals.realize_numbers(tokens.split()) is None

    @pytest.mark.parametrize("numeral", ["2", "3/2", "0.37", "101", "-1/3", "1e300", "x1"])
    def test_the_integer_fraction_format_is_unchanged(self, numeral: str) -> None:
        assert numerals.spell(numeral, numerals.CONSTANTS_FORMAT) == numerals.spell_numeral(numeral)


class TestVocabulary:
    def test_the_format_is_read_from_the_alphabet(self, exact_tokenizer: Tokenizer) -> None:
        assert exact_tokenizer.constants_format == numerals.EXACT_FORMAT
        masked = Tokenizer.from_config(get_path("configs", "test", "tokenizer.yaml"))
        assert masked.constants_format == numerals.CONSTANTS_FORMAT

    def test_a_declared_format_must_match_the_alphabet(self) -> None:
        config = _exact_tokenizer_config()
        config["constants_format"] = numerals.CONSTANTS_FORMAT
        with pytest.raises(ValueError, match="its alphabet is the 'uint_frac_exact' format's"):
            Tokenizer.from_config(config)
        config = _exact_tokenizer_config()
        config["special_tokens"].remove("_7")
        with pytest.raises(ValueError, match="lacks"):
            Tokenizer.from_config(config)

    def test_the_harness_serves_both_formats(self, exact_tokenizer: Tokenizer) -> None:
        from flash_ansr.flash_ansr import FlashANSR

        FlashANSR._validate_checkpoint(SimpleNamespace(tokenizer=exact_tokenizer))
        FlashANSR._validate_checkpoint(SimpleNamespace(
            tokenizer=Tokenizer.from_config(get_path("configs", "test", "tokenizer.yaml"))))


class TestKeepDecision:
    @pytest.mark.parametrize("value", [
        Fraction(20), Fraction(1, 2), Fraction(-2), Fraction(-4, 3), Fraction(223, 10), Fraction(33, 40),
        Fraction(1000), Fraction(8000), Fraction(300_000), Fraction(10 ** 6), Fraction(10 ** 23),
        Fraction(1, 1000), Fraction(39, 10_000), Fraction(1, 200), Fraction(1, 70), Fraction(1, 700),
        Fraction(1, 10 ** 30),
    ])
    def test_simplipy_keeps_these_exact(self, engine: SimpliPyEngine, value: Fraction) -> None:
        for role in (Role.COEFFICIENT, Role.ADDEND):
            for mode in ("strict", "permissive"):
                assert numerals.number_form(engine, value, role, mode) == "exact"

    @pytest.mark.parametrize("value", [Fraction(4096), Fraction(81, 256), Fraction(32, 27), Fraction(101, 2),
                                       Fraction(3936734, 1_000_000)])
    def test_simplipy_refuses_these(self, engine: SimpliPyEngine, value: Fraction) -> None:
        for role in (Role.COEFFICIENT, Role.ADDEND):
            assert numerals.number_form(engine, value, role, "permissive") != "exact"

    def test_an_engine_without_number_form_is_refused(self) -> None:
        with pytest.raises(RuntimeError, match="number_form"):
            numerals.check_number_form(SimpleNamespace())

    def test_a_site_value_follows_the_change_of_units(self) -> None:
        assert numerals.site_value("1/2", 0.5) == Fraction(1, 2)
        assert numerals.site_value("1/3", float(Fraction(1, 3)) * 32) == Fraction(32, 3)
        assert numerals.site_value("-3", -3 * 2.0 ** -7) == Fraction(-3, 128)
        assert numerals.site_value("x1", 1.0) is None
        with pytest.raises(ValueError, match="power of two"):
            numerals.site_value("1/2", 1.5)
        with pytest.raises(ValueError, match="power of two"):
            numerals.site_value("1/2", -0.5)


def _spell_target(engine: SimpliPyEngine, expression: list, scale: float = 1.0, mode: str = "permissive"):
    target = tagged_canonical(engine, list(engine.simplify(expression, mode=mode)), mode=mode)
    skeleton, values = mask_literals_positional(engine, target, keep_specials=True)
    site_numerals = literal_numerals(engine, target, keep_specials=True)
    from flash_ansr.utils.skeleton import fittable_slots
    fittable = fittable_slots(engine, target)
    values = [v * scale if fit else v for v, fit in zip(values, fittable)]
    counts = dict.fromkeys(NUMBER_VALUE_COUNTER_KEYS, 0)
    spelled = target_numerals(engine, target, site_numerals, values, numerals.EXACT_FORMAT, mode, counts)
    tokens, _, n_out = serialize_numeral_tokens(skeleton, spelled, numerals.EXACT_FORMAT)
    return skeleton, fittable, spelled, tokens, counts, n_out


class TestTargets:
    @pytest.mark.parametrize("expression, kept, placeholders", [
        (["*", "20", "x1"], [Fraction(20)], 0),
        (["*", "2.5", "pow", "x1", "1.5"], [Fraction(5, 2)], 0),
        (["+", "*", "3.936734", "x1", "0.5"], [Fraction(1, 2)], 1),
        (["*", "4096", "x1"], [], 1),
        (["*", "22.3", "exp", "*", "-2", "x1"], [Fraction(-2), Fraction(223, 10)], 0),
        (["*", "1e23", "x1"], [Fraction(10 ** 23)], 0),
        (["*", "0.0039", "x1"], [Fraction(39, 10_000)], 0),
        (["*", "1.5", "pow", "x1", "0.31640625"], [Fraction(3, 2)], 0),
        (["*", "128", "x1"], [Fraction(128)], 0),
    ])
    def test_fittable_numbers_are_values_where_simplipy_keeps_them(
            self, engine: SimpliPyEngine, expression: list, kept: list, placeholders: int) -> None:
        skeleton, fittable, spelled, tokens, counts, n_out = _spell_target(engine, expression)
        assert n_out == 0
        values = sorted(numerals.numeral_fraction(s) for s, fit in zip(spelled, fittable) if fit and s is not None)
        assert values == sorted(kept), (spelled, tokens)
        assert counts["n_fittable_values"] == len(kept)
        assert counts["n_fittable_placeholders"] == placeholders == tokens.count(MASKED_CONSTANT_TOKEN)
        # Reading the target back gives the skeleton with each written number in its place.
        expected: list[str] = []
        site = 0
        for token in skeleton:
            if token != MASKED_CONSTANT_TOKEN:
                expected.append(token)
                continue
            numeral = spelled[site]
            site += 1
            if numeral is None:
                expected.append(MASKED_CONSTANT_TOKEN)
                continue
            value = numerals.numeral_fraction(numeral)
            expected.extend([numerals.NEG_TOKEN, numerals.fraction_numeral(-value)] if value < 0
                            else [numerals.fraction_numeral(value)])
        assert numerals.realize_numbers(tokens) == expected

    def test_a_structural_number_is_written_at_any_size(self, engine: SimpliPyEngine) -> None:
        _, _, _, tokens, _, n_out = _spell_target(engine, ["*", "3.936734", "pow", "x1", "0.31640625"])
        assert n_out == 0
        assert tokens[tokens.index("pow"):tokens.index("pow") + 6] == ["pow", "x1", "<frac>", "<81>", "<25>", "_6"]

    def test_a_changed_unit_re_values_the_written_number(self, engine: SimpliPyEngine) -> None:
        _, fittable, spelled, _, _, _ = _spell_target(engine, ["*", "1.5", "x1"], scale=2.0 ** 5)
        assert [s for s, fit in zip(spelled, fittable) if fit] == ["48"]
        # 2/3 has no exact float; the written value is still exactly 64/3, not the float's decimal
        _, fittable, spelled, _, _, _ = _spell_target(engine, ["*", "2/3", "x1"], scale=2.0 ** 5)
        assert [s for s, fit in zip(spelled, fittable) if fit] == ["64/3"]
        with pytest.raises(ValueError, match="power of two"):
            _spell_target(engine, ["*", "1.5", "x1"], scale=3.0)

    def test_pi_stays_the_symbol(self, engine: SimpliPyEngine) -> None:
        """SimpliPy's canonical form factors pi out of a number (2 pi x1), so the 2 is a value and pi the symbol."""
        _, _, _, tokens, counts, _ = _spell_target(engine, ["*", "6.283185307179586", "x1"])
        assert tokens == ["<mul>", "<2>", "np.pi", "x1", "</mul>"]
        assert counts["n_fittable_pi"] == 0

    def test_the_integer_fraction_format_masks_every_fittable_number(self, engine: SimpliPyEngine) -> None:
        target = tagged_canonical(engine, ["*", "20", "pow", "x1", "1.5"], mode=None)
        _, values = mask_literals_positional(engine, target, keep_specials=True)
        site_numerals = literal_numerals(engine, target, keep_specials=True)
        counts = dict.fromkeys(NUMBER_VALUE_COUNTER_KEYS, 0)
        spelled = target_numerals(engine, target, site_numerals, values, numerals.CONSTANTS_FORMAT, None, counts)
        assert sorted(s for s in spelled if s is not None) == ["3/2"]
        assert counts == dict.fromkeys(NUMBER_VALUE_COUNTER_KEYS, 0)


class TestStream:
    def test_the_stream_writes_values_and_counts_them(self, exact_tokenizer: Tokenizer) -> None:
        vocab = list(exact_tokenizer.vocab)
        with FlashANSRDataset(source=_source(), tokenizer=exact_tokenizer, target_dialect="tagged") as dataset:
            for batch in dataset.iterate(steps=2, batch_size=8):
                batch = dataset.collate(batch, device=torch.device("cpu"))
                for row in range(batch["input_ids"].shape[0]):
                    tokens = [vocab[i] for i in batch["input_ids"][row].tolist()]
                    body = tokens[tokens.index("<expression>") + 1:tokens.index("</expression>")]
                    assert numerals.realize_numbers(body) is not None, body
            counters = dataset.stream_counters
        assert all(key in counters for key in NUMBER_VALUE_COUNTER_KEYS)
        assert counters["n_fittable_values"] + counters["n_fittable_placeholders"] > 0

    def test_the_dataset_refuses_an_engine_without_number_form(self, exact_tokenizer: Tokenizer,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delattr(SimpliPyEngine, "number_form")
        with pytest.raises(RuntimeError, match="number_form"):
            FlashANSRDataset(source=_source(), tokenizer=exact_tokenizer, target_dialect="tagged")


class TestDecode:
    def test_the_model_realizes_values(self, exact_tokenizer: Tokenizer) -> None:
        from flash_ansr.model.flash_ansr_model import FlashANSRModel

        model = SimpleNamespace(tokenizer=exact_tokenizer)
        model._realize_numerals = lambda ids: FlashANSRModel._realize_numerals(model, ids)
        ids = exact_tokenizer.encode(["<mul>", "neg", "<frac>", "<22>", "_3", "<10>", "pow", "x1", "<40>", "_9",
                                      "_6", "</mul>"])
        realized = FlashANSRModel._realize_emission(model, ids)
        assert realized == ["<mul>", "neg", "223/10", "pow", "x1", "4096", "</mul>"]
        bad = exact_tokenizer.encode(["<mul>", "<1>", "_2", "x1", "</mul>"])
        assert FlashANSRModel._realize_emission(model, bad) is None

    def test_a_prior_candidate_is_written_like_a_target(self, exact_tokenizer: Tokenizer,
                                                        engine: SimpliPyEngine) -> None:
        from flash_ansr.prior import encode_candidate

        encoded = encode_candidate(["*", "2.5", "pow", "x1", "1.5"], engine=engine, tokenizer=exact_tokenizer,
                                   wrap=True)
        assert encoded is not None
        tokens = [exact_tokenizer.vocab[i] for i in encoded[0]]
        assert "<constant>" not in tokens and tokens.count("<frac>") == 2
