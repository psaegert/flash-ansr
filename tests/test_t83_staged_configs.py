"""The T8.3 staged runs (owner 2026-11-13) are T8.1-120M plus exactly the changes of their stage.

Three cumulative 120M runs on SimpliPy 0.14 test T8.3's changes before the 0.15 run: S1 the training mechanics
(gated decoder self-attention, margin cross-entropy), S2 adds the units augmentation and real-valued unused input
columns, S3 the family-coherence prior and the complexity spread prompt. Each run is compared with the one before it
(S1 with T8-120M), so a config must not change anything else. Read as YAML only.
"""
import pytest
import yaml

from flash_ansr import get_path
from flash_ansr.data.distractors import validate_distractor_block
from flash_ansr.data.units import validate_units_block
from flash_ansr.model.flash_ansr_model import FRESH_RUN_SETTINGS
from flash_ansr.train.train import FRESH_RUN_TRAIN_SETTINGS

FILES = ["model.yaml", "train.yaml", "dataset_train.yaml", "dataset_val.yaml", "catalog_train.yaml", "tokenizer.yaml"]

# What each pool's bare name resolved to on 2026-11-13 (HF snapshot b798ad3d): the versions T8 and T8.1 held out.
PINNED_VERSIONS = {"fastsrb": 2}


def _load(config: str, name: str) -> dict:
    with open(get_path("configs", config, name)) as f:
        return yaml.safe_load(f)


def _without(mapping: dict, *keys: str) -> dict:
    return {key: value for key, value in mapping.items() if key not in keys}


@pytest.mark.parametrize("name", FILES)
def test_stage_1_is_t81_plus_its_two_changes(name: str):
    base, stage = _load("v25.0-T8.1-120M", name), _load("v25.0-T8.3-S1-120M", name)
    if name == "model.yaml":
        assert stage["decoder_self_attn_gate"] is True and stage["decoder_cross_attn_gate"] is False
        assert _without(stage, "decoder_self_attn_gate", "decoder_cross_attn_gate") == base
    elif name == "train.yaml":
        assert stage["cross_entropy"] == "margin" and "cross_entropy" not in base
        assert _without(stage, "cross_entropy") == base
    elif name == "catalog_train.yaml":
        pinned = [f"{pool}@{PINNED_VERSIONS.get(pool, 1)}" for pool in base["holdout_pools"]]
        assert stage["holdout_pools"] == pinned
        assert _without(stage, "holdout_pools") == _without(base, "holdout_pools")
    else:
        assert stage == base


def test_stage_1_is_a_valid_fresh_run_on_simplipy_014():
    model, train = _load("v25.0-T8.3-S1-120M", "model.yaml"), _load("v25.0-T8.3-S1-120M", "train.yaml")
    for key, value in FRESH_RUN_SETTINGS.items():
        if key == "encoder_absent_inputs":
            continue  # the zero encoding became the fresh-run rule after stage 1, which trained with the old one
        assert model[key] == value, key
    for key, value in FRESH_RUN_TRAIN_SETTINGS.items():
        if key == "optimizer_input_projections":
            continue  # the AdaMuon role rule came after stage 1, which trained with the pre-rule grouping
        assert train[key] == value, key
    assert "legacy_train_settings" not in train and "legacy_model_settings" not in train
    assert model["simplipy_engine"] == _load("v25.0-T8.3-S1-120M", "catalog_train.yaml")["simplipy_engine"] == "acj-5-4-llm"
    # T8-120M's schedule, so its checkpoints line up step for step
    with open(get_path("configs", "v25.0-T8-120M", "train.yaml")) as f:
        t8 = yaml.safe_load(f)
    for key in ("steps", "batch_size", "lr_schedule", "optimizer", "z_loss_weight"):
        assert train.get(key) == t8.get(key), key


@pytest.mark.parametrize("name", FILES)
def test_stage_2_is_stage_1_plus_units_and_distractors(name: str):
    base, stage = _load("v25.0-T8.3-S1-120M", name), _load("v25.0-T8.3-S2-120M", name)
    if name == "dataset_train.yaml":
        # arm Uh exactly as T8.3 carries it, and the distractor prior the owner ruled on 2026-11-13
        assert validate_units_block(stage["units_block"]) == _load("v25.0-T8.3-120M", name)["units_block"]
        assert validate_distractor_block(stage["distractor_block"]) == {"p_instance": 0.2, "p_continue": 0.5}
        assert _without(stage, "units_block", "distractor_block") == base
    else:
        assert stage == base


SPREAD = {"median": 20000, "log_sd": 1.0}


@pytest.mark.parametrize("name", FILES)
def test_stage_3_is_stage_2_plus_coherence_and_the_complexity_spread(name: str):
    base, stage = _load("v25.0-T8.3-S2-120M", name), _load("v25.0-T8.3-S3-120M", name)
    if name == "catalog_train.yaml":
        # T8.3's coherence prior restricted to SimpliPy 0.14's operators: same alpha, same 0.14 families
        t83 = _load("v25.0-T8.3-120M", name)["family_affinity"]
        affinity = stage["family_affinity"]
        assert affinity["concentration"] == t83["concentration"] == 0.35
        assert affinity["independent"] == t83["independent"]
        assert affinity["families"] == {family: ops for family, ops in t83["families"].items()
                                        if family not in ("erf", "integer", "harmonic", "bessel")}
        placed = {op for ops in affinity["families"].values() for op in ops} | set(affinity["independent"])
        assert placed == {op for op, weight in stage["operator_weights"].items()
                          if weight > 0 and op not in ("+", "-", "*", "/", "neg", "inv")}
        assert _without(stage, "family_affinity") == base
    elif name in ("dataset_train.yaml", "dataset_val.yaml"):
        assert stage["complexity_block"] == {**base["complexity_block"], "spread": SPREAD}
        assert _without(stage, "complexity_block") == _without(base, "complexity_block")
    else:
        assert stage == base


# Ablations of stage 1 (owner 2026-11-14): (self-attention gate, margin cross-entropy) per run, 200k steps each.
ABLATIONS = {"ctrl": (False, False), "margin": (False, True), "gate": (True, False)}


@pytest.mark.parametrize("run", sorted(ABLATIONS))
@pytest.mark.parametrize("name", FILES)
def test_the_stage_1_ablations_change_one_thing_each(run: str, name: str):
    gate, margin = ABLATIONS[run]
    base, ablation = _load("v25.0-T8.3-S1-120M", name), _load(f"v25.0-T8.3-{run}-120M", name)
    if name == "model.yaml":
        assert ablation.get("decoder_self_attn_gate", False) is gate
        assert ablation.get("decoder_cross_attn_gate", False) is False
        assert _without(ablation, "decoder_self_attn_gate", "decoder_cross_attn_gate") == \
            _without(base, "decoder_self_attn_gate", "decoder_cross_attn_gate")
    elif name == "train.yaml":
        assert ablation["steps"] == 200_000
        assert ablation.get("cross_entropy", "softmax") == ("margin" if margin else "softmax")
        assert set(ablation.get("legacy_train_settings") or {}) == (set() if margin else {"cross_entropy"})
        assert _without(ablation, "steps", "cross_entropy", "legacy_train_settings") == \
            _without(base, "steps", "cross_entropy")
    else:
        assert ablation == base


@pytest.mark.parametrize("name", FILES)
def test_ctrl2_reruns_ctrl_and_t8cfg_drops_only_t81s_flags(name: str):
    ctrl = _load("v25.0-T8.3-ctrl-120M", name)
    assert _load("v25.0-T8.3-ctrl2-120M", name) == ctrl
    t8cfg = _load("v25.0-T8.3-t8cfg-120M", name)
    if name == "model.yaml":
        flags = ("encoder_mask_query_norms", "sanitize_input_num")
        assert all(ctrl[key] is True and t8cfg[key] is False for key in flags)
        assert _without(t8cfg, *flags) == _without(ctrl, *flags)
        # T8-120M's own model config, which predates the two keys (absent = False)
        with open(get_path("configs", "v25.0-T8-120M", "model.yaml")) as f:
            t8 = yaml.safe_load(f)
        assert _without(t8cfg, *flags) == t8 and not any(t8.get(key, False) for key in flags)
    elif name == "train.yaml":
        assert set(t8cfg["legacy_model_settings"]) == {"encoder_mask_query_norms", "sanitize_input_num"}
        assert _without(t8cfg, "legacy_model_settings") == ctrl
    else:
        assert t8cfg == ctrl
