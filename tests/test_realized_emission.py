"""The candidate post-processing hands on is the one the model EMITTED.

Post-processing uses two representations for two jobs: a dedup key, which may be lossy, and the candidate
payload, which may not. A beam that mixes a bare `<constant>` (a free parameter) with a spelled number (`<2>`,
`<frac> <3> <2>`) must come out as it went in, so the spelled number reaches the refiner as the model wrote it.
These tests pin that separation.
"""
import pytest

from flash_ansr import get_path
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.model.flash_ansr_model import FlashANSRModel


@pytest.fixture(scope="module")
def tokenizer() -> Tokenizer:
    return Tokenizer.from_config(get_path("configs", "test", "tokenizer.yaml"))


@pytest.fixture(scope="module")
def engine():  # type: ignore[no-untyped-def]
    from simplipy import SimpliPyEngine
    return SimpliPyEngine.load("base", install=True)


class _Host:
    """The attributes `_postprocess_sampled` actually reads."""

    _realize_numerals = FlashANSRModel._realize_numerals
    _realize_emission = FlashANSRModel._realize_emission
    _postprocess_sampled = FlashANSRModel._postprocess_sampled
    extract_valid_raw_expressions = FlashANSRModel.extract_valid_raw_expressions

    def __init__(self, tokenizer, engine):  # type: ignore[no-untyped-def]
        self.tokenizer = tokenizer
        self.simplipy_engine = engine


def _seq(tokenizer: Tokenizer, *body: str) -> list[int]:
    return [int(tokenizer[token]) for token in ("<bos>", "<expression>", *body, "</expression>", "<eos>")]


class TestPostProcessingPreservesTheEmission:
    def test_a_mixed_beam_survives_intact(self, tokenizer, engine):  # type: ignore[no-untyped-def]
        host = _Host(tokenizer, engine)
        masked = _seq(tokenizer, "<mul>", "<constant>", "x1", "</mul>")
        mixed = _seq(tokenizer, "<mul>", "<constant>", "pow", "x1", "<frac>", "<3>", "<2>", "</mul>")
        for label, beam in (("all masked", masked), ("mixed", mixed)):
            kept, _scores, _valid = host._postprocess_sampled(
                [list(beam)], [0.0], simplify=True, unique=True, valid_only=True)
            assert kept, label
            assert list(kept[0]) == list(beam), f"{label}: the payload was rewritten"

    def test_an_all_spelled_beam_still_survives(self, tokenizer, engine):  # type: ignore[no-untyped-def]
        host = _Host(tokenizer, engine)
        beam = _seq(tokenizer, "pow", "x1", "<2>")
        kept, _scores, _valid = host._postprocess_sampled(
            [list(beam)], [0.0], simplify=True, unique=True, valid_only=True)
        assert kept and list(kept[0]) == list(beam)

    def test_the_dedup_key_is_the_emitted_expression_so_values_separate_candidates(self, tokenizer, engine):  # type: ignore[no-untyped-def]
        """Two beams differing only in a SPELLED number are two candidates; identical ones are one."""
        host = _Host(tokenizer, engine)
        two = _seq(tokenizer, "pow", "x1", "<2>")
        three = _seq(tokenizer, "pow", "x1", "<3>")
        kept, _s, _v = host._postprocess_sampled([list(two), list(three)], [0.0, -1.0],
                                                 simplify=True, unique=True, valid_only=True)
        assert len(kept) == 2
        kept, _s, _v = host._postprocess_sampled([list(two), list(two)], [0.0, -1.0],
                                                 simplify=True, unique=True, valid_only=True)
        assert len(kept) == 1

    def test_a_malformed_number_is_dropped(self, tokenizer, engine):  # type: ignore[no-untyped-def]
        host = _Host(tokenizer, engine)
        beam = _seq(tokenizer, "pow", "x1", "<frac>", "<3>")
        kept, _s, _v = host._postprocess_sampled([list(beam)], [0.0], simplify=True, unique=True, valid_only=True)
        assert kept == []

    def test_the_chunked_path_keys_on_the_same_realization(self, tokenizer, engine):  # type: ignore[no-untyped-def]
        """`extract_valid_raw_expressions` must produce the simplify_map KEYS `_postprocess_sampled`
        looks up -- otherwise the parallel simplify silently misses and the two paths diverge."""
        host = _Host(tokenizer, engine)
        beam = _seq(tokenizer, "<mul>", "<constant>", "pow", "x1", "<frac>", "<3>", "<2>", "</mul>")
        keys = host.extract_valid_raw_expressions([list(beam)])
        assert len(keys) == 1 and "3/2" in keys[0] and "<constant>" in keys[0], keys


class TestSugarSpellsItsFactor:
    """`mult4` asserts the coefficient IS 4; rewriting it to `* <constant>` discards a prediction."""

    def test_exact_factors(self, tokenizer):  # type: ignore[no-untyped-def]
        if "mult4" not in tokenizer.token2idx:
            pytest.skip("the test vocabulary has no integer-factor sugar")
        assert tokenizer.constantify_expression(["mult4", "x1"], exact=True) == ["*", "4", "x1"]
        assert tokenizer.constantify_expression(["mult4", "x1"]) == ["*", "<constant>", "x1"]
