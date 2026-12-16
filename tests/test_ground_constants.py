"""Ground constants (``np.pi``, ``np.e``) in candidates: written as the training stream writes them."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from simplipy import SimpliPyEngine
from symbolic_data.token_ops import tagged_canonical

from flash_ansr import Tokenizer
from flash_ansr.data.serialization import serialize_numeral_tokens
from flash_ansr.data.streaming import target_numerals, write_target
from flash_ansr.oracle import oracle_beams
from flash_ansr.prior import PriorSampler, encode_candidate
from flash_ansr.utils.paths import get_path

#: concrete expressions in binary prefix; the tests read them in their tagged canonical form
CASES = {
    "pi*x1 + e*x2": ["+", "*", "np.pi", "x1", "*", "np.e", "x2"],
    "2*pi*x1": ["*", "2", "*", "np.pi", "x1"],
    "e^x1": ["pow", "np.e", "x1"],
    "pi + 1.5*x1": ["+", "np.pi", "*", "1.5", "x1"],
    "pi*x1^2": ["*", "np.pi", "pow", "x1", "2"],
    "x1/(4*pi)": ["/", "x1", "*", "4", "np.pi"],
    "pi^2*x1": ["*", "pow", "np.pi", "2", "x1"],
    "x1/pi": ["/", "x1", "np.pi"],
    "sqrt(pi)*x1": ["*", "pow", "np.pi", "0.5", "x1"],
    "3/4*pi*x1": ["*", "0.75", "*", "np.pi", "x1"],
    "x1/(2*pi*x2)": ["/", "x1", "*", "2", "*", "np.pi", "x2"],
    "x1^2/(4*pi)": ["*", "0.25", "*", "pow", "np.pi", "-1", "pow", "x1", "2"],
    "e*x1 + 1.5": ["+", "*", "np.e", "x1", "1.5"],
}


@pytest.fixture(scope="module")
def engine() -> SimpliPyEngine:
    return SimpliPyEngine.load("acj-4-llm_0.16", install=True)


@pytest.fixture(scope="module")
def tokenizer() -> Tokenizer:
    """A tagged-dialect vocabulary in the exact constants format, with np.pi and np.e."""
    return Tokenizer.from_config(get_path("configs", "v27.0-M-lc", "tokenizer.yaml"))


def _stream_ids(engine: SimpliPyEngine, tokenizer: Tokenizer, expression: list[str]) -> tuple[list[str], list[int]]:
    """The training stream's target for ``expression``: its tagged canonical form and token ids."""
    problem = SimpleNamespace(skeleton=list(expression), constants=[])
    _, target, skeleton, literals, numerals = write_target(engine, problem, None)
    spelled = target_numerals(engine, target, numerals, literals, tokenizer.constants_format)
    tokens, _numeric, _out = serialize_numeral_tokens(skeleton, spelled, tokenizer.constants_format)
    return target, tokenizer.encode(["<expression>", *tokens, "</expression>"], oov="raise")


class TestEncode:
    @pytest.mark.parametrize("name", list(CASES))
    def test_a_ground_constant_is_written_as_the_stream_writes_it(self, engine, tokenizer, name):
        target, stream_ids = _stream_ids(engine, tokenizer, CASES[name])
        encoded = encode_candidate(target, engine=engine, tokenizer=tokenizer, wrap=True)
        assert encoded is not None
        assert encoded[0] == list(stream_ids)
        if any(t in ("np.pi", "np.e") for t in target):
            assert any(t in ("np.pi", "np.e") for t in encoded[1])

    def test_a_binary_prefix_expression_is_not_a_tagged_vocabulary_word(self, engine, tokenizer):
        # encoded as given: the caller passes the tagged canonical form
        assert encode_candidate(CASES["pi*x1 + e*x2"], engine=engine, tokenizer=tokenizer, wrap=True) is None


class TestOracle:
    def test_the_oracle_gives_a_candidate_for_a_law_with_ground_constants(self, engine, tokenizer):
        truth = tagged_canonical(engine, CASES["pi*x1 + e*x2"])
        beams, log_probs, completed, _rewards = oracle_beams(truth, engine=engine, tokenizer=tokenizer)
        assert len(beams) == 1 and completed == [True]
        assert [tokenizer.vocab[i] for i in beams[0]] == [
            "<expression>", "<add>", "<mul>", "np.pi", "x1", "</mul>", "<mul>", "np.e", "x2", "</mul>", "</add>",
            "</expression>"]


class TestPrior:
    def test_a_draw_with_a_ground_constant_is_kept(self, engine, monkeypatch):
        tokenizer = Tokenizer.from_config(get_path("configs", "test", "tokenizer.yaml"))
        catalog = {      # any small catalog: its draw is replaced below
            "type": "lample_charton", "simplipy_engine": "base", "holdout_pools": [],
            "sample_strategy": {"n_operator_distribution": "length_proportional", "min_operators": 1,
                                "max_operators": 3, "power": 1, "max_length": 15, "max_tries": 4,
                                "independent_dimensions": True},
            "allow_nan": False, "simplify": True,
            "literal_prior": {"name": "normal", "kwargs": {"loc": 0, "scale": 5}},
            "support_sampler": {
                "support_prior": {"name": "uniform", "kwargs": {"low": -5, "high": 5, "min_value": -5, "max_value": 5}},
                "n_support_prior": {"name": "uniform", "kwargs": {"low": 4, "high": 16, "min_value": 4,
                                                                  "max_value": 16}},
            },
            "variables": ["x1", "x2"], "operator_weights": {"+": 10, "*": 10},
        }
        sampler = PriorSampler(catalog, engine=engine, tokenizer=tokenizer, seed=0)
        monkeypatch.setattr(sampler.catalog, "sample_skeleton",
                            lambda **_: (["*", "np.pi", "x1"], None, []))
        drawn = sampler.draw_one()
        assert drawn is not None and sampler.n_discarded == 0
        assert "np.pi" in drawn[1] and "np.pi" in [tokenizer.vocab[i] for i in drawn[0]]
