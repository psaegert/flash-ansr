"""The v25.0-T8.3 configs state the owner's T8.3 rulings and stay internally consistent.

The rulings: 2026-11-03 (the new operators, the coherence prior), 2026-12-05 (the operator tiers), 2026-12-08 (the
holdout list stays local), 2026-12-11 (no gates, no QK-norm) and 2026-12-12 (erfc and harmonic at 0.01; the
vocabulary is exactly what the stream can write). Read as
YAML only, so nothing here builds a model or a catalog.
"""
import pathlib
import re

import pytest
import yaml

from flash_ansr import get_path
from flash_ansr.data.data import _validate_complexity_forms
from flash_ansr.data.serialization import TAGGED_BAG_OPERATORS, TAGGED_LATTICE_BAGS
from flash_ansr.data.units import validate_units_block
from flash_ansr.model.flash_ansr_model import FRESH_RUN_SETTINGS, REMOVED_MODEL_KEYS
from flash_ansr.preprocessing.prompt_serialization import complexity_form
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
    # the removed attention options are not even written as false: the config names only what the model has
    assert not set(model) & set(REMOVED_MODEL_KEYS)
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


def test_the_streams_state_three_complexity_forms_and_training_has_distractors():
    train, val = _load("dataset_train.yaml"), _load("dataset_val.yaml")
    for stream in (train, val):
        block = stream["complexity_block"]
        assert block["forms"] == {"exact": 1, "spread": 1, "bounds": 1}
        assert block["spread"] == block["bounds"] == {"median": 20000, "log_sd": 1.0}
        assert "p_hypothesize" not in block   # the complexity is stated only
    assert train["distractor_block"] == {"p_instance": 0.2, "p_continue": 0.5}
    assert "distractor_block" not in val
    assert "<range>" in _load("tokenizer.yaml")["special_tokens"]


def test_complexity_forms_are_normalized_and_refuse_nonsense():
    assert _validate_complexity_forms({"exact": 1, "spread": 1, "bounds": 2}) == \
        {"exact": 0.25, "spread": 0.25, "bounds": 0.5}
    assert _validate_complexity_forms({"exact": 1, "bounds": 0}) == {"exact": 1.0}
    for bad in ({}, {"range": 1}, {"exact": -1}, {"exact": 0}, [1, 2]):
        with pytest.raises(ValueError):
            _validate_complexity_forms(bad)


def test_the_inference_classifier_tells_the_three_forms_apart():
    assert complexity_form(30000) == ("exact", (30000.0,))
    assert complexity_form((3e4, 2e4)) == ("spread", (3e4, 2e4))
    assert complexity_form({"mean": 3e4, "std": 2e4}) == ("spread", (3e4, 2e4))
    assert complexity_form({"low": 1e4, "high": 5e4}) == ("bounds", (1e4, 5e4))
    for bad in ({"low": 5, "high": 1}, {"lo": 1, "hi": 2}, (1, 2, 3), "30000"):
        with pytest.raises(TypeError):
            complexity_form(bad)


def test_no_tracked_config_holds_a_machine_path():
    # owner 2026-12-08: the repository is public; machine paths (cluster workspaces, home directories) stay in
    # *.local.yaml files, which git ignores
    offenders = []
    for path in pathlib.Path(get_path("configs")).rglob("*.yaml"):
        if path.name.endswith(".local.yaml"):
            continue
        text = path.read_text(errors="replace")
        if re.search(r"/gpfs/|/home/[A-Za-z]|/Users/[A-Za-z]", text):
            offenders.append(str(path))
    assert offenders == []


def test_the_prior_has_no_size_cap():
    # owner 2026-12-06: T8's max_length 35 rejected 8 % of draws; max_operators stays as the size distribution's support
    strategy = _load("catalog_train.yaml")["sample_strategy"]
    assert strategy["max_length"] == float("inf") and strategy["max_operators"] == 17


def test_the_streams_simulate_the_noise_model_with_errors_in_x_and_bars():
    # owner 2026-12-05: structure x shape x level, composed structures, errors in x, bars; 2026-12-06: value-dependent
    # bars quoted from the reading, so a bar never gives the clean value away. 2026-12-12: no noise block.
    noise_sd = pytest.importorskip("symbolic_data.noise")
    if not hasattr(noise_sd, "apply_noise_full"):
        pytest.skip("needs symbolic-data 0.19.0+noisebars2")
    assert _load("model.yaml")["encoder_error_bars"] is True
    for name in ("dataset_train.yaml", "dataset_val.yaml"):
        cfg = _load(name)
        assert cfg["error_bars"] is True
        assert "noise_block" not in cfg
        raw = cfg["source"]["sampling"]["noise"]
        assert "types" not in raw
        assert raw["structure"]["weights"] == {"homoscedastic": 0.40, "proportional": 0.30, "power": 0.10,
                                               "input": 0.10, "random": 0.10}
        assert raw["structure"]["p_composed"] == 0.25
        assert raw["shape"]["weights"] == {"gaussian": 0.50, "uniform": 0.05, "laplace": 0.10, "student_t": 0.10,
                                           "cauchy": 0.05, "skew_normal": 0.10, "asymmetric_laplace": 0.05,
                                           "lognormal": 0.05}
        assert raw["structure"]["random_log_sd"] == [0.25, 1.0]
        assert raw["x"] == {"p_instance": 0.20, "columns": {"mean": 0.5, "concentration": 1.0},
                            "level": [1.0e-4, 0.1], "level_log_sd": 0.5, "p_shared_model": 0.5}
        assert raw["error_bars"] == {"styles": {"none": 0.62, "y_only": 0.13, "all": 0.20, "ragged": 0.05},
                                     "p_ragged": 0.5}
        spec = noise_sd.NoiseSpec.parse(raw)
        assert spec.structure is not None and spec.x is not None and spec.error_bars is not None
    from symbolic_data.noise_registry import STRUCTURES
    assert all(getattr(STRUCTURES[s], "reads_value", False) for s in ("proportional", "power"))
    assert not any(getattr(STRUCTURES[s], "reads_value", False) for s in ("homoscedastic", "input", "random"))
