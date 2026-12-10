"""The T8.3 rehearsal (owner 2026-12-05): its config states the owner's rulings, and the three new pieces behave.

- the config: one attention fix everywhere, distractors, three complexity forms, operator tiers, 2M steps, <range>;
- the complexity forms: validation, the inference-side classifier, the prompt serializer's range block;
- the attention fix: QK-norm makes the logits independent of the query/key scale, the encoder gate is on the query
  stream, and cached decoding with QK-norm and RoPE equals the full forward pass.
"""
import pathlib
import re

import pytest
import torch
import yaml

from flash_ansr import get_path
from flash_ansr.data.data import _validate_complexity_forms
from flash_ansr.model.decoders.components import Attention, RotaryEmbedding
from flash_ansr.model.encoders.set_transformer import MultiheadAttentionBlock
from flash_ansr.model.flash_ansr_model import FRESH_RUN_SETTINGS
from flash_ansr.preprocessing.prompt_serialization import complexity_form

NAME = "v25.0-T8.3-rehearsal-120M"
TIER_HIGH = {"erf", "erfc", "atan2", "max", "min", "besselj"}
#: the tier-0.25 operators drawn from the binary pool: weight 0.07 puts each near a quarter of exp's share of expressions
#: (review 2026-12-06: at 0.25 atan2 was in as many expressions as exp)
TIER_HIGH_BINARY = {"atan2", "max", "min"}
TIER_LOW = {"floor", "ceil", "mod", "harmonic", "bessely", "besseli", "besselk"}


def _load(name: str) -> dict:
    with open(get_path("configs", NAME, name)) as f:
        return yaml.safe_load(f)


def test_the_model_carries_the_attention_fix_everywhere_and_every_fresh_run_fix():
    model = _load("model.yaml")
    for key in ("decoder_self_attn_gate", "decoder_cross_attn_gate", "decoder_attn_qk_norm", "encoder_attn_gate",
                "encoder_attn_qk_norm"):
        assert model[key] is True, key
    for key, value in FRESH_RUN_SETTINGS.items():
        if key == "encoder_absent_inputs":
            continue  # the zero encoding became the fresh-run rule after the rehearsal started with the old one
        assert model[key] == value, key
    # SimpliPy 0.15.1 ships one 36-operator engine; acj-5-4-llm_0.15, which the release configs name, was never mined
    assert model["simplipy_engine"] == _load("catalog_train.yaml")["simplipy_engine"] == "acj-4-llm_0.15"


def test_the_new_operators_sit_in_two_tiers_and_the_old_weights_are_unchanged():
    weights = _load("catalog_train.yaml")["operator_weights"]
    assert all(weights[op] == (0.07 if op in TIER_HIGH_BINARY else 0.25) for op in TIER_HIGH)
    assert all(weights[op] == 0.05 for op in TIER_LOW)
    with open(get_path("configs", "v25.0-T8.3-120M", "catalog_train.yaml")) as f:
        release = yaml.safe_load(f)["operator_weights"]
    assert {op: w for op, w in weights.items() if op not in TIER_HIGH | TIER_LOW} == \
        {op: w for op, w in release.items() if op not in TIER_HIGH | TIER_LOW}


def test_the_streams_state_three_complexity_forms_and_training_has_distractors():
    train, val = _load("dataset_train.yaml"), _load("dataset_val.yaml")
    for stream in (train, val):
        block = stream["complexity_block"]
        assert block["forms"] == {"exact": 1, "spread": 1, "bounds": 1}
        assert block["spread"] == block["bounds"] == {"median": 20000, "log_sd": 1.0}
    assert train["distractor_block"] == {"p_instance": 0.2, "p_continue": 0.5}
    assert "distractor_block" not in val
    assert "<range>" in _load("tokenizer.yaml")["special_tokens"]


def test_training_runs_2m_steps_with_t7s_proportions_and_the_margin_loss():
    train = _load("train.yaml")
    assert train["steps"] == 2_000_000 and train["cross_entropy"] == "margin"
    # YAML reads 1e-4 (no dot) as a string; the trainer converts, as for every config since T7.
    assert [[step, float(lr)] for step, lr in train["lr_schedule"]] == \
        [[0, 0.0], [15_000, 1e-4], [1_600_000, 1e-4], [2_000_000, 0.0]]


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


def test_qk_norm_makes_the_encoder_attention_blind_to_the_query_and_key_scale():
    torch.manual_seed(0)
    block = MultiheadAttentionBlock(16, 16, 16, n_heads=4, bias=False, use_gate=True, use_qk_norm=True)
    query, key_value = torch.randn(2, 5, 16), torch.randn(2, 7, 16)
    before = block(query, key_value)
    with torch.no_grad():
        block.w_q.weight.mul_(1000.0)
        block.w_kv.weight[:16].mul_(10.0)
    assert torch.allclose(block(query, key_value), before, atol=1e-5)
    assert block.w_g is not None and block.w_g.in_features == 16


def test_cached_decoding_with_qk_norm_and_rope_equals_the_full_forward_pass():
    torch.manual_seed(0)
    attention = Attention(32, 4, use_rope=True, use_gate=True, use_qk_norm=True).eval()
    rope = RotaryEmbedding(8, max_seq_len=16)
    x = torch.randn(1, 6, 32)
    full = attention(x, x, rope(x, 6), is_causal=True)
    cache, steps = None, []
    for t in range(6):
        cos, sin = rope(x, t + 1)
        out, cache = attention(x[:, t:t + 1], x[:, t:t + 1], (cos[:, :, t:t + 1], sin[:, :, t:t + 1]), past_key_value=cache,
                               use_cache=True)
        steps.append(out)
    assert torch.allclose(torch.cat(steps, dim=1), full, atol=1e-5)


def _fixed_decoder():  # the rehearsal's decoder flags on a tiny model
    from flash_ansr.model.decoders.transformer import TransformerDecoder
    torch.manual_seed(0)
    return TransformerDecoder(
        vocab_size=37, input_dim=16, model_dim=32, n_layers=2, n_heads=4, max_seq_len=64, ffn_hidden_dim=64,
        dropout=0.0, use_rope_self_attn=True, gate_self_attn=True, gate_cross_attn=True, qk_norm_self_attn=True,
        qk_norm_cross_attn=True,
    ).eval()


def test_every_decoder_path_agrees_with_the_attention_fix_on():
    from flash_ansr.model.decoders.static_kv import StaticKVCache
    dec = _fixed_decoder()
    assert sum(".q_norm." in k or ".k_norm." in k for k in dec.state_dict()) == 2 * 2 * 2
    torch.manual_seed(1)
    memory, tokens = torch.randn(2, 5, 16), torch.randint(0, 37, (2, 9))
    with torch.no_grad():
        full = dec.forward(tokens, memory)
        h, cache = dec.forward(tokens[:, :4], memory, use_cache=True)
        static = StaticKVCache(n_layers=2, batch=2, n_heads=4, head_dim=8, max_len=64, device=h.device, dtype=h.dtype)
        static.seed_from_dynamic(cache)
        cached, worst = [h], 0.0
        for t in range(4, 9):
            h, cache = dec.forward(tokens[:, t:t + 1], memory, past_key_values=cache, use_cache=True)
            h_static = dec.forward_static(tokens[:, t:t + 1], memory, None, static, position=t)
            worst = max(worst, (h - h_static).abs().max().item())
            cached.append(h)
    torch.testing.assert_close(torch.cat(cached, dim=1), full, rtol=1e-5, atol=1e-5)
    assert worst < 1e-5


def test_the_rehearsal_model_builds_with_the_fix_in_every_attention_block():
    from flash_ansr.model.encoders.set_transformer import SetTransformer
    torch.manual_seed(0)
    enc = SetTransformer(input_dim=8, output_dim=16, model_dim=16, n_heads=4, n_isab=2, n_sab=1, n_inducing_points=4,
                         n_seeds=3, attn_gate=True, attn_qk_norm=True)
    blocks = [m for m in enc.modules() if isinstance(m, MultiheadAttentionBlock)]
    assert len(blocks) == 2 * 2 + 1 + 1  # two per ISAB, the SAB, the PMA
    assert all(b.w_g is not None and b.q_norm is not None and b.k_norm is not None for b in blocks)
    assert enc(torch.randn(2, 11, 8)).shape == (2, 3, 16)
    plain = SetTransformer(input_dim=8, output_dim=16, model_dim=16, n_heads=4, n_isab=2, n_sab=1,
                           n_inducing_points=4, n_seeds=3)
    assert not any("w_g" in k or "_norm.weight" in k and ("q_norm" in k or "k_norm" in k) for k in plain.state_dict())


def test_the_holdout_list_stays_out_of_git():
    # owner 2026-12-08: the pool list (local builds of srbf's unpublished next release, restricted sets) and the cache
    # path live in an untracked local file the catalog names; the run held out 293 entries
    catalog = _load("catalog_train.yaml")
    assert catalog["holdout_pools"] == "./holdout.local.yaml" and "holdout_cache" not in catalog
    local = pathlib.Path(get_path("configs", NAME, "holdout.local.yaml"))
    if not local.exists():
        pytest.skip("holdout.local.yaml is local and not on this machine")
    spec = yaml.safe_load(local.read_text())
    pools = spec["holdout_pools"]
    assert len(pools) == 293 and len(set(pools)) == len(pools) and spec["holdout_cache"]
    assert sorted(p for p in pools if "@" in p) == \
        ["grammarvae@1", "nonic@1", "pagie@1", "physo-class@1", "r-rationals@1", "sine@1"]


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


def test_the_decoder_holds_a_hypothesized_noise_block():
    # owner 2026-12-06: at 256, 1.25 % of hypothesized noise blocks (grouped) were skipped; at 512 none in 16,384
    assert _load("model.yaml")["decoder_max_seq_len"] == 512


def test_the_streams_simulate_the_noise_model_with_errors_in_x_and_bars():
    # owner 2026-12-05: structure x shape x level, composed structures, errors in x, bars (design doc, sec. 2-4);
    # 2026-12-06: value-dependent bars quoted from the reading, so a bar never gives the clean value away
    noise_sd = pytest.importorskip("symbolic_data.noise")
    if not hasattr(noise_sd, "apply_noise_full"):
        pytest.skip("needs symbolic-data 0.19.0+noisebars2")
    assert _load("model.yaml")["encoder_error_bars"] is True
    for name in ("dataset_train.yaml", "dataset_val.yaml"):
        cfg = _load(name)
        assert cfg["error_bars"] is True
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
        assert cfg["noise_block"] == {"p_present": 0.10, "p_hypothesize": 0.25}
    from flash_ansr.data.noise_block import NOISE_TOKENS
    assert set(NOISE_TOKENS) <= set(_load("tokenizer.yaml")["special_tokens"])
    # value-dependent bars quoted from the reading (symbolic-data 0.19.0+noisebars5)
    from symbolic_data.noise_registry import STRUCTURES
    assert all(getattr(STRUCTURES[s], "reads_value", False) for s in ("proportional", "power"))
    assert not any(getattr(STRUCTURES[s], "reads_value", False) for s in ("homoscedastic", "input", "random"))
