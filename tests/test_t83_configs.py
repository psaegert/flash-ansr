"""The v25.0-T8.3 configs state the owner's T8.3 rulings and stay internally consistent.

The rulings: 2026-11-03 (the new operators, the coherence prior), 2026-12-05 (the operator tiers), 2026-12-08 (the
holdout list stays local), 2026-12-11 (no gates, no QK-norm) and 2026-12-12 (erfc and harmonic at 0.01; the
vocabulary is exactly what the stream can write). Read as
YAML only, so nothing here builds a model or a catalog.
"""
import pathlib

import pytest
import yaml

from flash_ansr import get_path
from flash_ansr.data.serialization import TAGGED_BAG_OPERATORS, TAGGED_LATTICE_BAGS
from flash_ansr.data.units import validate_units_block
from flash_ansr.model.flash_ansr_model import FRESH_RUN_SETTINGS
from flash_ansr.train.train import FRESH_RUN_TRAIN_SETTINGS

NEW_OPERATORS = {"floor", "ceil", "erf", "erfc", "harmonic", "max", "min", "mod", "atan2", "besselj", "bessely",
                 "besseli", "besselk"}
# Owner 2026-12-05 tiers (a tier is a share of expressions; the binary-pool operators max, min and atan2 carry the
# weight that lands them there), and 2026-12-12 for erfc and harmonic.
NEW_OPERATOR_WEIGHTS = {"erf": 0.25, "besselj": 0.25, "max": 0.07, "min": 0.07, "atan2": 0.07,
                        "floor": 0.05, "ceil": 0.05, "mod": 0.05, "bessely": 0.05, "besseli": 0.05, "besselk": 0.05,
                        "erfc": 0.01, "harmonic": 0.01}
ENGINE = "acj-4-llm_0.16"


def _load(name: str, size: str = "120M") -> dict:
    with open(get_path("configs", f"v25.0-T8.3-{size}", name)) as f:
        return yaml.safe_load(f)


def test_the_model_has_no_gates_or_qk_norm_and_carries_every_fix():
    model = _load("model.yaml")
    for key in ("decoder_self_attn_gate", "decoder_cross_attn_gate", "decoder_attn_qk_norm", "encoder_attn_gate",
                "encoder_attn_qk_norm"):
        assert model[key] is False, key
    for key, value in FRESH_RUN_SETTINGS.items():
        assert model[key] == value, key
    assert model["simplipy_engine"] == ENGINE


def test_training_uses_the_margin_cross_entropy():
    train = _load("train.yaml")
    for key, value in FRESH_RUN_TRAIN_SETTINGS.items():
        if key == "optimizer_input_projections":
            assert train["optimizer"]["kwargs"]["input_projections"] == value
        else:
            assert train[key] == value, key
    assert "legacy_train_settings" not in train and "legacy_model_settings" not in train


def test_the_training_stream_carries_arm_uh():
    block = validate_units_block(_load("dataset_train.yaml")["units_block"])
    assert block == {"p_identity": 0.5, "log2_scale_max": 100, "log2_literal_max": 100, "max_redraws": 400}
    assert "units_block" not in _load("dataset_val.yaml")


def test_the_catalog_has_the_new_operators_and_the_coherence_prior():
    catalog = _load("catalog_train.yaml")
    weights = catalog["operator_weights"]
    assert set(NEW_OPERATOR_WEIGHTS) == NEW_OPERATORS
    assert {op: weights[op] for op in NEW_OPERATORS} == NEW_OPERATOR_WEIGHTS
    affinity = catalog["family_affinity"]
    assert affinity["concentration"] == 0.35
    placed = [op for ops in affinity["families"].values() for op in ops] + list(affinity["independent"])
    assert len(placed) == len(set(placed))
    # The function nodes of the depth prior: the unary operators and the binary ones with a literal slot, except the
    # transparent neg/inv. Each must sit in exactly one family or be independent (symbolic-data refuses otherwise).
    binary = {"+", "-", "*", "/", "pow", "rootn", "max", "min", "mod", "atan2", "besselj", "bessely", "besseli",
              "besselk"}
    slotted = set(catalog["typed_slots"])
    functions = {op for op, w in weights.items() if w > 0 and (op not in binary or op in slotted)} - {"neg", "inv"}
    assert set(placed) == functions
    assert catalog["simplipy_engine"] == ENGINE


def test_every_catalog_operator_is_in_the_vocabulary_or_written_as_a_bag():
    # owner 2026-12-12: the vocabulary is exactly what the stream can write, so + - * / max min (bags in the tagged
    # dialect) are not tokens; the exact set is checked against the engine in test_integer_numerals
    operators = set(_load("tokenizer.yaml")["operators"])
    bags = set(TAGGED_BAG_OPERATORS) | set(TAGGED_LATTICE_BAGS)
    weights = set(_load("catalog_train.yaml")["operator_weights"])
    assert weights <= operators | bags
    assert not operators & bags


def test_the_holdout_list_stays_local():
    # owner 2026-12-08: the pool list stays out of git; the catalog names an untracked local file beside it
    catalog = _load("catalog_train.yaml")
    assert catalog["holdout_pools"] == "./holdout.local.yaml" and "holdout_cache" not in catalog
    local = pathlib.Path(get_path("configs", "v25.0-T8.3-120M", "holdout.local.yaml"))
    if not local.exists():
        pytest.skip("holdout.local.yaml is local and not on this machine")
    spec = yaml.safe_load(local.read_text())
    assert spec["holdout_pools"] and len(set(spec["holdout_pools"])) == len(spec["holdout_pools"])
    assert spec["holdout_cache"]


def test_the_holdout_key_is_precise():
    # owner 2026-11-28: precise matching from now on; T8.3 names its key instead of riding the default
    assert _load("catalog_train.yaml")["holdout_family"] == "precise"


@pytest.mark.parametrize("name", ["model.yaml", "train.yaml", "dataset_train.yaml", "dataset_val.yaml",
                                  "catalog_train.yaml", "tokenizer.yaml"])
def test_every_file_parses(name: str):
    assert isinstance(_load(name), dict)
