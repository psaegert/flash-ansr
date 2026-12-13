"""Problems the source could not realize are counted, by reason and, when named, by operator.

symbolic-data yields a placeholder for an entry it could not realize (its placeholder protocol); the stream worker skips
it. The skip is counted with the other stream counters (``n_placeholders_skipped``), split by reason, and, when the
placeholder names its skeleton, by each catalog operator in that skeleton.
"""
import pytest
import torch
from symbolic_data import Problem

from flash_ansr import get_path
from flash_ansr.data import FlashANSRDataset
from flash_ansr.data.streaming import count_placeholder, placeholder_counter_keys
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.utils.config_io import load_config

OPERATOR_WEIGHTS = {"+": 10, "-": 10, "*": 10, "sin": 2, "log": 1, "neg": 1}


class _Catalog:
    operator_weights = OPERATOR_WEIGHTS


def _counts() -> dict[str, int]:
    return dict.fromkeys(placeholder_counter_keys(_Catalog()), 0)


def test_the_keys_are_fixed_by_the_catalog() -> None:
    keys = placeholder_counter_keys(_Catalog())
    assert keys[:4] == ["n_placeholders_skipped", "placeholders_skipped_reason/max_trials_exhausted",
                        "placeholders_skipped_reason/entry_error", "placeholders_skipped_unnamed"]
    assert keys[4:] == [f"placeholders_skipped_op/{op}" for op in sorted(OPERATOR_WEIGHTS)]
    assert placeholder_counter_keys(object()) == keys[:4]          # a catalog without operators: no split


def test_a_named_placeholder_counts_once_under_each_operator_it_holds() -> None:
    counts = _counts()
    count_placeholder(counts, Problem.placeholder(["x1", "x2"], "max_trials_exhausted",
                                                  skeleton=("log", "+", "log", "x1", "<constant>", "x2")))
    assert counts["n_placeholders_skipped"] == 1
    assert counts["placeholders_skipped_reason/max_trials_exhausted"] == 1
    assert counts["placeholders_skipped_op/log"] == 1 and counts["placeholders_skipped_op/+"] == 1
    assert counts["placeholders_skipped_unnamed"] == 0
    assert sum(counts[f"placeholders_skipped_op/{op}"] for op in ("-", "*", "sin", "neg")) == 0


def test_other_reasons_and_unnamed_placeholders() -> None:
    counts = _counts()
    count_placeholder(counts, Problem.placeholder(["x1"], "entry 'E3' cannot compile", eq_id="E3"))
    assert counts["placeholders_skipped_reason/entry_error"] == 1
    assert counts["placeholders_skipped_unnamed"] == 1
    assert all(value == 0 for key, value in counts.items() if key.startswith("placeholders_skipped_op/"))


@pytest.fixture(scope="module")
def tokenizer() -> Tokenizer:
    return Tokenizer.from_config(load_config(get_path("configs", "test", "tokenizer.yaml")))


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
        "operator_weights": OPERATOR_WEIGHTS,
    })
    # log(-x1) has no valid point on the support box [1, 5]: every draw of it ends as a placeholder.
    catalog.skeletons = {("*", "<constant>", "x1"), ("log", "neg", "x1")}
    catalog.skeleton_codes = catalog.compile_codes()
    return ProblemSource({"catalog": catalog, "sampling": {"n_support": "prior", "n_validation": 0, "max_trials": 2}})


def test_the_stream_counts_the_placeholders_it_skips(tokenizer: Tokenizer) -> None:
    with FlashANSRDataset(source=_source(), tokenizer=tokenizer, target_dialect="tagged") as dataset:
        batches = list(dataset.iterate(steps=2, batch_size=8, num_workers=1, seed=0))
        counters = dict(dataset.stream_counters)
    assert len(batches) == 2
    for batch in batches:
        assert all("log" not in skeleton for skeleton in batch["skeleton"])
    total = counters["n_placeholders_skipped"]
    assert total > 0
    assert counters["placeholders_skipped_reason/max_trials_exhausted"] == total
    assert counters["placeholders_skipped_reason/entry_error"] == 0
    # Named (symbolic-data >= 0.21.1) or not, every skipped placeholder is log(-x1).
    assert counters["placeholders_skipped_op/log"] + counters["placeholders_skipped_unnamed"] == total
    assert counters["placeholders_skipped_op/log"] == counters["placeholders_skipped_op/neg"]
    assert counters["placeholders_skipped_op/sin"] == 0                   # every key reported, zeros included
    assert set(placeholder_counter_keys(_Catalog())) <= set(counters)
    assert torch.is_tensor(batches[0]["input_ids"])
