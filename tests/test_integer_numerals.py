"""The unsigned integer-fraction constants format (``uint_frac_masked``, flash_ansr.utils.numerals).

The decoder writes no constant values: a fittable literal is ``<constant>``, a structural integer in [0, 100] is
``<n>``, a structural rational in lowest terms with 2 <= q <= 100 and 1 <= p <= 100 is ``<frac> <p> <q>``, and any
other structural number is ``<constant>``. Numbers are spelled from SimpliPy's numeral string, never from a float.
A canonical form has no negative structural number, so the format has no negative integers.
"""
import copy
from fractions import Fraction

import pytest
import torch
from simplipy import SimpliPyEngine
from symbolic_data.token_ops import tagged_canonical

from test_task_blocks import _source

from flash_ansr import FlashANSRDataset, get_path
from flash_ansr.data.serialization import MASKED_CONSTANT_TOKEN, serialize_numeral_tokens, tagged_target_tokens
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.preprocessing import CapabilityUnavailable, emission_flag_token
from flash_ansr.utils import numerals
from flash_ansr.utils.config_io import load_config
from flash_ansr.utils.ieee754 import IEEE754_SPECIAL_TOKENS
from flash_ansr.utils.skeleton import fittable_slots, literal_numerals, mask_literals_positional


def _numeral_tokenizer_config() -> dict:
    """The v24 template vocabulary in the integer-fraction format: IEEE tokens out, numeral tokens in."""
    config = copy.deepcopy(load_config(get_path("configs", "v24-template", "tokenizer.yaml")))
    ieee = set(IEEE754_SPECIAL_TOKENS)
    config["special_tokens"] = [token for token in config["special_tokens"] if token not in ieee]
    config["special_tokens"] += list(numerals.NUMERAL_SPECIAL_TOKENS)
    config["constants_format"] = numerals.CONSTANTS_FORMAT
    return config


@pytest.fixture(scope="module")
def numeral_tokenizer() -> Tokenizer:
    return Tokenizer.from_config(_numeral_tokenizer_config())


@pytest.fixture(scope="module")
def ieee_tokenizer() -> Tokenizer:
    return Tokenizer.from_config(load_config(get_path("configs", "v24-template", "tokenizer.yaml")))


@pytest.fixture(scope="module")
def engine() -> SimpliPyEngine:
    return SimpliPyEngine.load("acj-4-llm_0.16", install=True)


class TestSpelling:
    @pytest.mark.parametrize("numeral, tokens", [
        ("2", ["<2>"]),
        ("2.0", ["<2>"]),
        ("100", ["<100>"]),
        ("0", ["<0>"]),
        ("3/2", ["<frac>", "<3>", "<2>"]),
        ("1/3", ["<frac>", "<1>", "<3>"]),
        ("0.5", ["<frac>", "<1>", "<2>"]),
        ("0.37", ["<frac>", "<37>", "<100>"]),
        ("6/4", ["<frac>", "<3>", "<2>"]),
    ])
    def test_a_number_in_the_set_is_spelled_exactly(self, numeral: str, tokens: list) -> None:
        assert numerals.spell_numeral(numeral) == tokens

    @pytest.mark.parametrize("numeral", [
        "101", "-1", "-100", "-1/3", "-0.5", "1/101", "101/2", "1/1.01", "0.3333333333333333", "3.141592653589793",
        "1e300", "inf", "nan", "x1", "<constant>", "np.pi", "",
    ])
    def test_a_number_outside_the_set_has_no_spelling(self, numeral: str) -> None:
        assert numerals.spell_numeral(numeral) is None

    def test_every_spelling_reads_back_to_its_value(self) -> None:
        values = {Fraction(n) for n in range(0, 101)}
        values |= {Fraction(p, q) for q in range(2, 101) for p in range(1, 101)}
        for value in values:
            spelled = numerals.spell_value(value)
            assert spelled is not None, value
            realized = numerals.realize_numbers(spelled)
            assert realized is not None and len(realized) == 1
            assert numerals.numeral_fraction(realized[0]) == value

    @pytest.mark.parametrize("tokens", [
        ["<frac>", "<2>", "<4>"],      # not lowest terms
        ["<frac>", "<3>", "<1>"],      # an integer written as a fraction
        ["<frac>", "<0>", "<5>"],      # zero written as a fraction
        ["<frac>", "<3>", "<0>"],      # zero denominator
        ["<frac>", "<3>"],             # cut short
        ["<frac>", "x1", "<2>"],       # not an integer
        ["pow", "x1", "<frac>"],
    ])
    def test_a_malformed_fraction_is_not_a_number(self, tokens: list) -> None:
        assert numerals.realize_numbers(tokens) is None

    def test_other_tokens_pass_through(self) -> None:
        assert numerals.realize_numbers(["<mul>", "<constant>", "pow", "x1", "<2>", "</mul>"]) == \
            ["<mul>", "<constant>", "pow", "x1", "2", "</mul>"]

    def test_the_format_has_no_negative_integers(self) -> None:
        assert numerals.INTEGER_TOKENS[0] == "<0>" and numerals.INTEGER_TOKENS[-1] == "<100>"
        assert len(numerals.NUMERAL_SPECIAL_TOKENS) == 102
        with pytest.raises(ValueError, match="outside"):
            numerals.integer_token(-1)


class TestSerializer:
    def test_none_keeps_the_placeholder_and_out_of_set_becomes_one(self) -> None:
        skeleton = ["<mul>", "<constant>", "pow", "x1", "<constant>", "rootn", "x2", "<constant>", "</mul>"]
        tokens, numeric, n_out = serialize_numeral_tokens(skeleton, [None, "3/2", "150"])
        assert tokens == ["<mul>", "<constant>", "pow", "x1", "<frac>", "<3>", "<2>", "rootn", "x2",
                          "<constant>", "</mul>"]
        assert n_out == 1
        assert len(numeric) == len(tokens) and all(v != v for v in numeric), "no value on the numeric channel"

    def test_a_count_mismatch_refuses(self) -> None:
        with pytest.raises(ValueError, match="mismatch"):
            serialize_numeral_tokens(["pow", "x1", "<constant>"], [])


class TestTargetsFromTheEngine:
    """The training path on hand-written laws: tagged canonical, roles, spelling, read back."""

    @pytest.mark.parametrize("expression, body", [
        (["pow", "x1", "2"], ["pow", "x1", "<2>"]),
        (["*", "2.5", "pow", "x1", "1.5"], ["<mul>", "<constant>", "pow", "x1", "<frac>", "<3>", "<2>", "</mul>"]),
        (["rootn", "x1", "3"], ["rootn", "x1", "<3>"]),
        (["besselj", "2", "x1"], ["besselj", "<2>", "x1"]),
        (["bessely", "1", "x1"], ["bessely", "<constant>", "x1"]),
        (["mod", "x1", "3"], ["mod", "x1", "<constant>"]),
        (["*", "3", "x1"], ["<mul>", "<constant>", "x1", "</mul>"]),
        (["pow", "x1", "150"], ["pow", "x1", "<constant>"]),
        (["*", "np.pi", "pow", "x1", "2"], ["<mul>", "np.pi", "pow", "x1", "<2>", "</mul>"]),
    ])
    def test_structural_numbers_are_spelled_and_free_parameters_masked(
            self, engine: SimpliPyEngine, expression: list, body: list) -> None:
        target = tagged_canonical(engine, expression, mode=None)
        skeleton, values = mask_literals_positional(engine, target, keep_specials=True)
        site_numerals = literal_numerals(engine, target, keep_specials=True)
        fittable = fittable_slots(engine, target)
        assert len(site_numerals) == len(values) == len(fittable)
        tokens, _, _ = serialize_numeral_tokens(
            skeleton, [None if fit else numeral for numeral, fit in zip(site_numerals, fittable)])
        assert tokens == body
        realized = numerals.realize_numbers(tokens)
        assert realized is not None
        for numeral, fit, token in zip(site_numerals, fittable, [t for t in realized if t not in skeleton]):
            assert fit or numerals.numeral_fraction(token) == numerals.numeral_fraction(numeral)

    @pytest.mark.parametrize("mode", ["strict", "permissive"])
    @pytest.mark.parametrize("expression", [
        # every negative structural number the T8.3 prior can draw: pow exponents, rootn indices (typed slots), and
        # negative Bessel orders and a power of a power for good measure
        ["pow", "x1", "-2"], ["pow", "x1", "-5"], ["pow", "x1", "-0.5"], ["pow", "x1", "-0.25"],
        ["pow", "x1", "-1.5"], ["pow", "x1", "-2.5"], ["pow", "x1", "-0.75"], ["pow", "exp", "x1", "-3/2"],
        ["rootn", "x1", "-2"], ["rootn", "x1", "-5"],
        ["besselj", "-1", "x1"], ["besselj", "-2", "x1"], ["besseli", "-1", "x1"], ["besseli", "-2", "x1"],
        ["pow", "pow", "x1", "2", "-3"],
    ])
    def test_a_negative_structural_number_is_written_positive(self, engine: SimpliPyEngine, expression: list,
                                                              mode: str) -> None:
        """Why the format has no negative integers: the canonical form writes a negative power as the reciprocal
        of the positive one (a <div> bag) and folds a negative Bessel order by symmetry, so each of these targets
        spells its structural number exactly, from the positive integers. The stream's path: the catalog's
        simplified expression, then the tagged canonical."""
        target = tagged_canonical(engine, list(engine.simplify(expression, mode=mode)), mode=mode)
        assert "inv" not in target, target
        skeleton, _ = mask_literals_positional(engine, target, keep_specials=True)
        site_numerals = literal_numerals(engine, target, keep_specials=True)
        fittable = fittable_slots(engine, target)
        tokens, _, n_out = serialize_numeral_tokens(
            skeleton, [None if fit else numeral for numeral, fit in zip(site_numerals, fittable)])
        assert n_out == 0, (target, tokens)
        assert any(token in numerals.INTEGER_VALUES for token in tokens), (target, tokens)
        assert MASKED_CONSTANT_TOKEN not in tokens, (target, tokens)


class TestTokenizer:
    def test_the_format_is_read_from_the_alphabet(self, numeral_tokenizer: Tokenizer,
                                                  ieee_tokenizer: Tokenizer) -> None:
        assert numeral_tokenizer.constants_format == numerals.CONSTANTS_FORMAT
        assert ieee_tokenizer.constants_format == "ieee754_bytes_f64"

    def test_a_missing_numeral_token_refuses(self) -> None:
        config = _numeral_tokenizer_config()
        config["special_tokens"].remove("<37>")
        with pytest.raises(ValueError, match="<37>"):
            Tokenizer.from_config(config)

    def test_a_vocabulary_with_both_formats_refuses(self) -> None:
        config = _numeral_tokenizer_config()
        config["special_tokens"] += list(IEEE754_SPECIAL_TOKENS)
        with pytest.raises(ValueError, match="either way"):
            Tokenizer.from_config(config)

    def test_an_unknown_format_refuses_by_name(self) -> None:
        config = _numeral_tokenizer_config()
        config["constants_format"] = "decimal_digits"
        with pytest.raises(ValueError, match="decimal_digits"):
            Tokenizer.from_config(config)

    def test_the_signed_draft_format_refuses_by_name(self) -> None:
        # the draft vocabulary (integers -100..100) is not served: a configuration that declares it fails at load
        config = _numeral_tokenizer_config()
        config["constants_format"] = "int_frac_masked"
        with pytest.raises(ValueError, match="int_frac_masked"):
            Tokenizer.from_config(config)


class TestEmission:
    def test_fittable_is_the_only_format_and_needs_no_flag(self, numeral_tokenizer: Tokenizer) -> None:
        assert emission_flag_token("fittable", numeral_tokenizer) is None
        for emission in ("constants", "skeleton"):
            with pytest.raises(CapabilityUnavailable, match="fittable"):
                emission_flag_token(emission, numeral_tokenizer)

    def test_the_ieee_format_keeps_its_flags(self, ieee_tokenizer: Tokenizer) -> None:
        assert emission_flag_token("fittable", ieee_tokenizer) == "<mask_fittable>"
        assert emission_flag_token("constants", ieee_tokenizer) is None


class TestStream:
    def test_targets_carry_no_values_and_no_flags(self, numeral_tokenizer: Tokenizer) -> None:
        complexity = {"p_present": 0.5, "p_hypothesize": 0.0}
        vocab = list(numeral_tokenizer.vocab)
        with FlashANSRDataset(source=_source(), tokenizer=numeral_tokenizer, padding="zero",
                              target_dialect="tagged", complexity_block=complexity) as dataset:
            for batch in dataset.iterate(steps=2, batch_size=8):
                batch = dataset.collate(batch, device=torch.device("cpu"))
                for row in range(batch["input_ids"].shape[0]):
                    tokens = [vocab[i] for i in batch["input_ids"][row].tolist()]
                    body = tokens[tokens.index("<expression>") + 1:tokens.index("</expression>")]
                    # every literal of these skeletons is a coefficient: all fittable
                    assert MASKED_CONSTANT_TOKEN in body
                    assert not any(token in numerals.INTEGER_VALUES for token in body)
                    assert "<float>" not in body
                    assert not any(token in ("<mask_all>", "<mask_fittable>", "<hypothesize>") for token in tokens)
                    assert not bool(batch["task_mask"][row][tokens.index("<expression>"):].any()), \
                        "the whole body carries loss"

    @pytest.mark.parametrize("block, value", [
        ("mask_block", {"p_mask_all": 0.0, "p_mask_fittable": 0.0, "p_partial": 0.0, "p_placeheld": 0.5,
                        "p_predict_constants_flagged": 0.0, "p_predict_constants_partial": 0.0}),
        ("predict_y_block", {"p_present": 0.3, "p_conditional": 0.5, "min_n_support": 8}),
        ("complexity_block", {"p_present": 0.4, "p_hypothesize": 0.2}),
    ])
    def test_blocks_that_predict_a_number_refuse(self, numeral_tokenizer: Tokenizer, block: str,
                                                 value: dict) -> None:
        with pytest.raises(ValueError, match="predicts no number"):
            FlashANSRDataset(source=_source(), tokenizer=numeral_tokenizer, padding="zero",
                             target_dialect="tagged", **{block: value})

    def test_the_vocabulary_needs_only_what_a_tagged_target_can_hold(self) -> None:
        """+ - * / are bags in the tagged dialect, so a vocabulary without them streams; one without an operator
        the dialect writes as a token (sin) refuses by name."""
        config = _numeral_tokenizer_config()
        config["operators"] = [op for op in config["operators"] if op not in ("+", "-", "*", "/")]
        with FlashANSRDataset(source=_source(), tokenizer=Tokenizer.from_config(config), padding="zero",
                              target_dialect="tagged") as dataset:
            for batch in dataset.iterate(steps=1, batch_size=8):
                assert dataset.collate(batch, device=torch.device("cpu"))["input_ids"].shape[0] == 8
        config["operators"].remove("sin")
        with pytest.raises(ValueError, match="sin"):
            FlashANSRDataset(source=_source(), tokenizer=Tokenizer.from_config(config), padding="zero",
                             target_dialect="tagged")

    def test_the_explicit_dialect_refuses(self, numeral_tokenizer: Tokenizer) -> None:
        with pytest.raises(ValueError, match="tagged"):
            FlashANSRDataset(source=_source(), tokenizer=numeral_tokenizer, padding="zero",
                             target_dialect="explicit")

    def test_an_overlong_sequence_stops_the_stream(self, numeral_tokenizer: Tokenizer) -> None:
        with FlashANSRDataset(source=_source(), tokenizer=numeral_tokenizer, padding="zero",
                              target_dialect="tagged") as dataset:
            with pytest.raises(Exception, match="never truncates"):
                for _ in dataset.iterate(steps=1, batch_size=4, max_seq_len=5):
                    pass


class TestDecode:
    def test_the_model_realizes_spelled_numbers(self, numeral_tokenizer: Tokenizer) -> None:
        from types import SimpleNamespace

        from flash_ansr.model.flash_ansr_model import FlashANSRModel

        model = SimpleNamespace(tokenizer=numeral_tokenizer)
        model._realize_numerals = lambda ids: FlashANSRModel._realize_numerals(model, ids)
        ids = numeral_tokenizer.encode(["<mul>", "<constant>", "pow", "x1", "<frac>", "<3>", "<2>", "</mul>"])
        assert FlashANSRModel._realize_emission(model, ids) == ["<mul>", "<constant>", "pow", "x1", "3/2", "</mul>"]
        bad = numeral_tokenizer.encode(["pow", "x1", "<frac>", "<2>", "<4>"])
        assert FlashANSRModel._realize_emission(model, bad) is None

    def test_a_prior_candidate_is_written_like_a_target(self, numeral_tokenizer: Tokenizer,
                                                        engine: SimpliPyEngine) -> None:
        from flash_ansr.prior import encode_candidate

        encoded = encode_candidate(["*", "2.5", "pow", "x1", "1.5"], engine=engine, tokenizer=numeral_tokenizer,
                                   wrap=True)
        assert encoded is not None
        tokens = [numeral_tokenizer.vocab[i] for i in encoded[0]]
        assert "<constant>" in tokens and tokens[-4:] == ["<frac>", "<3>", "<2>", "</expression>"]


class TestFit:
    @staticmethod
    def _estimator(generation_config):  # type: ignore[no-untyped-def]
        from flash_ansr import FlashANSR
        from flash_ansr.model.flash_ansr_model import FlashANSRModel

        model_config = load_config(get_path("configs", "test", "model.yaml"))
        model_config["tokenizer"] = _numeral_tokenizer_config()
        torch.manual_seed(0)
        model = FlashANSRModel.from_config(model_config).eval()
        assert model.tokenizer.constants_format == numerals.CONSTANTS_FORMAT
        return FlashANSR(simplipy_engine=SimpliPyEngine.load("base", install=True), flash_ansr_model=model,
                         tokenizer=model.tokenizer, generation_config=generation_config,
                         refine={"n_restarts": 2}, compute={"workers": 0}, model_directory=None)

    def test_a_spelled_exponent_reaches_the_refiner_fixed(self) -> None:
        """The oracle path writes the law in the format, realizes it as the decoder's beams are realized, and
        refines it: the exponent is kept as written and only the coefficient is fitted."""
        import numpy as np

        from flash_ansr.utils.generation import OracleConfig

        nsr = self._estimator(OracleConfig(expression=["*", "2.5", "pow", "x1", "1.5"]))
        realized: list = []
        original = nsr.flash_ansr_model._realize_emission
        nsr.flash_ansr_model._realize_emission = lambda ids: realized.append(original(ids)) or realized[-1]
        X = np.random.default_rng(0).uniform(0.5, 3.0, size=(64, 1))
        result = nsr.fit(X, (2.5 * X[:, 0] ** 1.5).reshape(-1, 1))
        assert any(r is not None and "3/2" in r for r in realized), realized
        best = result.to_dataframe().iloc[0]
        assert best["fvu"] < 1e-10, best

    def test_a_decode_needs_no_flag(self) -> None:
        from flash_ansr import SoftmaxSamplingConfig

        nsr = self._estimator(SoftmaxSamplingConfig(draws=4))
        prefix = nsr._prepare_prompt_prefix(complexity=None)
        assert prefix is None or not any(token in prefix.tokens for token in ("<mask_fittable>", "<mask_all>"))

    def test_the_ieee_grammar_is_refused(self) -> None:
        from flash_ansr import SoftmaxSamplingConfig

        with pytest.raises(CapabilityUnavailable, match="constrain_ieee754"):
            self._estimator(SoftmaxSamplingConfig(draws=4, constrain_ieee754=True))


class TestRealRunConfig:
    def test_the_t83_tokenizer_serves_the_format(self) -> None:
        tokenizer = Tokenizer.from_config(get_path("configs", "v25.0-T8.3-120M", "tokenizer.yaml"))
        assert tokenizer.constants_format == numerals.CONSTANTS_FORMAT
        assert len(tokenizer) == 170
        for token in ("<mask_fittable>", "<predict_y>", "<noise>", "<hypothesize>", "<ieee754>", "<b00>"):
            assert token not in tokenizer

    def test_the_t83_vocabulary_is_exactly_what_the_stream_can_write(self, engine: SimpliPyEngine) -> None:
        """Owner 2026-12-12. The operator side is every token a tagged target of the catalog's engine can hold, and
        nothing else; the special side is the format's numbers, the complexity control, the expression wrappers,
        <pad>, <bos> and <eos>."""
        config = load_config(get_path("configs", "v25.0-T8.3-120M", "tokenizer.yaml"))
        catalog = load_config(get_path("configs", "v25.0-T8.3-120M", "catalog_train.yaml"))
        assert catalog["simplipy_engine"] == "acj-4-llm_0.16"
        assert set(config["operators"]) == tagged_target_tokens(engine.operator_arity)
        assert set(config["special_tokens"]) == {
            "<pad>", "<bos>", "<eos>", "<constant>", "<expression>", "</expression>", "<complexity>",
            "</complexity>", "<range>", "<float>", "np.pi", "np.e", *numerals.NUMERAL_SPECIAL_TOKENS}
        assert config["variables"] == [f"x{i}" for i in range(1, 18)]
