"""The v25.0-T8.3 configs state the T8.3 recipe and stay internally consistent.

The recipe: the new operators and the coherence prior, the operator tiers (erfc and harmonic at 0.01), a holdout list
that stays local, no attention gates and no QK-norm, and a vocabulary that is exactly what the stream can write. The
size family XS / S / M / L holds that recipe four times and differs in the model's shape only. Read as YAML only, so
nothing here builds a model or a catalog.
"""
import pathlib
import re

import pytest
import yaml

from flash_ansr import get_path
from flash_ansr.data.data import _validate_complexity_forms
from flash_ansr.data.serialization import TAGGED_BAG_OPERATORS, TAGGED_LATTICE_BAGS
from flash_ansr.data.units import validate_units_block
from flash_ansr.model.flash_ansr_model import FIXED_MODEL_SETTINGS, REMOVED_MODEL_KEYS
from flash_ansr.preprocessing.prompt_serialization import complexity_form
from symbolic_data.noise import NoiseSpec

NEW_OPERATORS = {"floor", "ceil", "erf", "erfc", "harmonic", "max", "min", "mod", "atan2", "besselj", "bessely",
                 "besseli", "besselk"}
# The tiers (a tier is a share of expressions; the binary-pool operators max, min and atan2 carry the weight that
# lands them there), with erfc and harmonic at 0.01.
NEW_OPERATOR_WEIGHTS = {"erf": 0.25, "besselj": 0.25, "max": 0.07, "min": 0.07, "atan2": 0.07,
                        "floor": 0.05, "ceil": 0.05, "mod": 0.05, "bessely": 0.05, "besseli": 0.05, "besselk": 0.05,
                        "erfc": 0.01, "harmonic": 0.01}
ENGINE = "acj-4-llm_0.16"

SIZES = ("XS", "S", "M", "L")
FILES = ("model.yaml", "train.yaml", "dataset_train.yaml", "dataset_val.yaml", "catalog_train.yaml", "tokenizer.yaml")
# The v25.0-T8 shapes (release 0.19.1: T8-3M, T8-20M, T8-120M, T8-1B), with each size's trained parameters (an element
# that receives gradient in training; the embedding rows of <pad>, <eos> and of 45 integer tokens the stream did not
# write in 71,680 examples are not counted).
SHAPES = {
    "XS": dict(encoder_dim=192, encoder_n_heads=3, encoder_n_isab=1, encoder_n_sab=1, encoder_ffn_hidden_dim=576,
               decoder_input_dim=192, decoder_model_dim=192, decoder_n_heads=3, decoder_n_layers=3,
               decoder_ffn_hidden_dim=576),
    "S": dict(encoder_dim=384, encoder_n_heads=6, encoder_n_isab=2, encoder_n_sab=2, encoder_ffn_hidden_dim=1152,
              decoder_input_dim=384, decoder_model_dim=384, decoder_n_heads=6, decoder_n_layers=6,
              decoder_ffn_hidden_dim=1152),
    "M": dict(encoder_dim=640, encoder_n_heads=10, encoder_n_isab=5, encoder_n_sab=5, encoder_ffn_hidden_dim=1920,
              decoder_input_dim=640, decoder_model_dim=640, decoder_n_heads=10, decoder_n_layers=10,
              decoder_ffn_hidden_dim=1920),
    "L": dict(encoder_dim=1280, encoder_n_heads=20, encoder_n_isab=10, encoder_n_sab=10, encoder_ffn_hidden_dim=3840,
              decoder_input_dim=1280, decoder_model_dim=1280, decoder_n_heads=20, decoder_n_layers=20,
              decoder_ffn_hidden_dim=3840),
}
TRAINED = {"XS": "3,878,571", "S": "24,414,891", "M": "124,805,931", "L": "960,939,691"}


def _load(name: str, size: str = "M") -> dict:
    with open(get_path("configs", f"v25.0-T8.3-{size}", name)) as f:
        return yaml.safe_load(f)


def test_the_model_writes_no_removed_or_fixed_option():
    model = _load("model.yaml")
    # the removed attention options are not even written as false: the config names only what the model has
    assert not set(model) & set(REMOVED_MODEL_KEYS)
    assert not set(FIXED_MODEL_SETTINGS) & set(model), "an option with one value is not written"
    assert model["simplipy_engine"] == ENGINE


def test_training_uses_the_margin_cross_entropy():
    train = _load("train.yaml")
    assert "cross_entropy" not in train, "an option with one value is not written"
    assert "input_projections" not in train["optimizer"]["kwargs"], "an option with one value is not written"
    assert "legacy_train_settings" not in train and "legacy_model_settings" not in train


def test_the_training_stream_carries_arm_uh():
    block = validate_units_block(_load("dataset_train.yaml")["units_block"])
    assert block == {"p_identity": 0.5, "log2_scale_max": 100, "log2_literal_max": 100, "max_redraws": 400}


def test_validation_reads_the_training_mix():
    # the training stream's recipe and per-example draws at the training rates, so each training curve has a
    # validation twin over the same mix; a fixed set adds only the file it is served from
    train, val = _load("dataset_train.yaml"), _load("dataset_val.yaml")
    assert {key: value for key, value in val.items() if key != "fixed_set"} == train
    assert val["condition_dropout"] == 0.1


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
    # the vocabulary is exactly what the stream can write, so + - * / max min (bags in the tagged
    # dialect) are not tokens; the exact set is checked against the engine in test_integer_numerals
    operators = set(_load("tokenizer.yaml")["operators"])
    bags = set(TAGGED_BAG_OPERATORS) | set(TAGGED_LATTICE_BAGS)
    weights = set(_load("catalog_train.yaml")["operator_weights"])
    assert weights <= operators | bags
    assert not operators & bags


@pytest.mark.parametrize("size", SIZES)
def test_the_holdout_list_stays_local(size: str):
    # the pool list stays out of git; the catalog names an untracked local file beside it
    catalog = _load("catalog_train.yaml", size)
    assert catalog["holdout_pools"] == "./holdout.local.yaml" and "holdout_cache" not in catalog
    local = pathlib.Path(get_path("configs", f"v25.0-T8.3-{size}", "holdout.local.yaml"))
    if not local.exists():
        pytest.skip("holdout.local.yaml is local and not on this machine")
    spec = yaml.safe_load(local.read_text())
    assert spec["holdout_pools"] and len(set(spec["holdout_pools"])) == len(spec["holdout_pools"])
    assert spec["holdout_cache"]


def test_the_holdout_key_is_precise():
    # precise holdout matching; T8.3 names its key instead of riding the default
    assert _load("catalog_train.yaml")["holdout_family"] == "precise"


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("name", FILES)
def test_every_file_parses(name: str, size: str):
    assert isinstance(_load(name, size), dict)


@pytest.mark.parametrize("size", SIZES)
def test_the_sizes_share_one_recipe(size: str):
    # every file but model.yaml is the M file (the first line names the size; model.yaml and train.yaml state the
    # size and its trained count), and model.yaml differs in the shape only
    for name in FILES:
        if name == "model.yaml":
            this, m = _load(name, size), _load(name)
            assert {k for k in set(this) | set(m) if this.get(k) != m.get(k)} <= set(SHAPES["M"])
        else:
            assert _load(name, size) == _load(name)
        if name not in ("model.yaml", "train.yaml"):
            lines = pathlib.Path(get_path("configs", f"v25.0-T8.3-{size}", name)).read_text().split("\n")
            m_lines = pathlib.Path(get_path("configs", "v25.0-T8.3-M", name)).read_text().split("\n")
            assert lines[0].startswith(f"# v25.0-T8.3-{size}: ") and lines[1:] == m_lines[1:]


@pytest.mark.parametrize("size", SIZES)
def test_each_size_takes_its_t8_shape_and_states_its_trained_count(size: str):
    model = _load("model.yaml", size)
    assert {key: model[key] for key in SHAPES[size]} == SHAPES[size]
    for name in ("model.yaml", "train.yaml"):
        lines = pathlib.Path(get_path("configs", f"v25.0-T8.3-{size}", name)).read_text().split("\n")
        text = " ".join(" ".join(line.lstrip("# ") for line in lines if line.startswith("#")).split())
        assert f"This is {size}," in text and f"Trained parameters: {TRAINED[size]} of" in text


def test_the_decoder_holds_512_tokens_and_the_trunk_at_most_5m_steps():
    # 512 is empirical (the longest of 262,144 training sequences had 94 tokens), not a bound; the 5M steps include
    # the cooldown, a branch that resumes a checkpoint with its own schedule
    assert _load("model.yaml")["decoder_max_seq_len"] == 512
    train = _load("train.yaml")
    assert train["steps"] == 5_000_000
    assert train["lr_schedule"][-1][0] == 5_000_000
    assert float(train["lr_schedule"][-1][1]) == float(train["lr_schedule"][-2][1]) == 1e-4


def test_the_streams_state_three_complexity_forms_and_carry_distractors():
    train, val = _load("dataset_train.yaml"), _load("dataset_val.yaml")
    for stream in (train, val):
        block = stream["complexity_block"]
        assert block["forms"] == {"exact": 1, "spread": 1, "bounds": 1}
        assert block["spread"] == block["bounds"] == {"median": 20000, "log_sd": 1.0}
        assert "p_hypothesize" not in block   # the complexity is stated only
    assert train["distractor_block"] == val["distractor_block"] == {"p_instance": 0.2, "p_continue": 0.5}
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
    # machine paths (cluster file systems, home directories) stay in *.local.yaml files, which git ignores
    offenders = []
    for path in pathlib.Path(get_path("configs")).rglob("*.yaml"):
        if path.name.endswith(".local.yaml"):
            continue
        text = path.read_text(errors="replace")
        if re.search(r"/gpfs/|/home/[A-Za-z]|/Users/[A-Za-z]", text):
            offenders.append(str(path))
    assert offenders == []


def test_the_prior_has_no_size_cap():
    # T8's max_length 35 rejected 8 % of draws; max_operators stays as the size distribution's support
    strategy = _load("catalog_train.yaml")["sample_strategy"]
    assert strategy["max_length"] == float("inf") and strategy["max_operators"] == 17


def test_the_streams_simulate_the_noise_model_with_errors_in_x_and_bars():
    # structure x shape x level, composed structures, errors in x, bars; value-dependent bars quoted from the
    # reading, so a bar never gives the clean value away; no noise block.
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
        spec = NoiseSpec.parse(raw)
        assert spec.structure is not None and spec.x is not None and spec.error_bars is not None
    from symbolic_data.noise_registry import STRUCTURES
    assert all(getattr(STRUCTURES[s], "reads_value", False) for s in ("proportional", "power"))
    assert not any(getattr(STRUCTURES[s], "reads_value", False) for s in ("homoscedastic", "input", "random"))
