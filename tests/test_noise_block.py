"""The noise block (owner 2026-12-05): the generating noise model as a task block, hypothesized or prompted."""
import copy
import math
import struct

import pytest
import torch

from flash_ansr import FlashANSRDataset, get_path
from flash_ansr.data.noise_block import NOISE_TOKENS, noise_items, parse_noise_items, quantize, resolve_columns
from flash_ansr.data.serialization import HYPOTHESIS_TOKEN
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.utils.config_io import load_config
from flash_ansr.utils.ieee754 import IEEE754_N_BYTES, byte_tokens_to_float64

VARS = ["x1", "x2", "x3"]


def test_values_are_rounded_to_five_significant_bits():
    for v in (0.0173, 1e-4, 0.3, 2.718, -7.5, 29.9):
        q = quantize(v)
        assert abs(q - v) <= abs(v) / 32 + 1e-300
        mantissa = struct.unpack(">Q", struct.pack(">d", q))[0] & ((1 << 52) - 1)
        assert mantissa & ((1 << 48) - 1) == 0, "the low six bytes are zero"
    assert quantize(0.0) == 0.0


def test_the_block_round_trips_every_part_of_a_draw():
    assert parse_noise_items(noise_items({"type": "clean"}, VARS)) == {"type": "clean"}
    draw = {"type": "power", "structure": "power", "power_exponent": 0.5, "composed": True, "floor_level": 0.002,
            "shape": "student_t", "shape_param": 3.7, "level": 0.04, "outlier_rate": 0.1,
            "x": {"2": {"structure": "random", "random_log_sd": 0.6, "shape": "laplace", "shape_param": None,
                        "level": 0.01, "composed": False},
                  "0": {"structure": "proportional", "shape": "lognormal", "shape_param": None, "level": 0.003,
                        "composed": False}}}
    out = parse_noise_items(noise_items(draw, VARS))
    assert out["structure"] == "power" and out["composed"] and out["shape"] == "student_t"
    assert out["power_exponent"] == quantize(0.5) and out["shape_param"] == quantize(3.7)
    assert out["level"] == quantize(0.04) and out["floor_level"] == quantize(0.002)
    assert list(out["x"]) == ["x1", "x3"], "inputs in column order"
    assert out["x"]["x3"]["structure"] == "random" and out["x"]["x3"]["random_log_sd"] == quantize(0.6)
    assert out["x"]["x1"]["shape"] == "lognormal", "each input states its whole model, not just a level"
    assert "outlier_rate" not in out, "outliers are the outlier head's hypothesis, not this block's"
    draw = {"type": "input", "structure": "input", "input_column": 1, "input_slope": -0.8, "composed": False,
            "shape": "gaussian", "shape_param": None, "level": 0.1}
    out = parse_noise_items(noise_items(draw, VARS))
    assert out["input_column"] == "x2" and out["input_slope"] == quantize(-0.8) and out["x"] == {}
    assert resolve_columns(out, VARS)["input_column"] == 1
    assert noise_items(0.05, VARS) is None and noise_items({"type": "additive", "level": 0.1}, VARS) is None
    with pytest.raises(ValueError, match="registry"):
        noise_items({"type": "sideways", "structure": "sideways", "shape": "gaussian", "level": 0.1}, VARS)


def test_inputs_that_share_a_model_are_one_group_with_a_level_each():
    shared = {"structure": "power", "power_exponent": 0.5, "shape": "student_t", "shape_param": 4.0, "composed": True,
              "floor_level": 0.001}
    draw = {"type": "homoscedastic", "structure": "homoscedastic", "shape": "gaussian", "shape_param": None,
            "composed": False, "level": 0.02,
            "x": {"0": dict(shared, level=0.01), "2": dict(shared, level=0.03),
                  "1": {"structure": "homoscedastic", "shape": "gaussian", "shape_param": None, "composed": False,
                        "level": 0.05}}}
    items = noise_items(draw, VARS)
    x = items[items.index(("<xnoise>", None)) + 1:]
    assert [t for t, _ in x[:3]] == ["x1", "x3", "<composed>"], "a group: its inputs, then the model once"
    assert x[-6:-4] == [(None, quantize(0.01)), (None, quantize(0.03))], "then one level per input, in order"
    assert x[-4:] == [("x2", None), ("<homoscedastic>", None), ("<gaussian>", None), (None, quantize(0.05))]
    out = parse_noise_items(items)
    assert list(out["x"]) == ["x1", "x3", "x2"], "groups by their first input"
    assert out["x"]["x1"] == dict(out["x"]["x3"], level=quantize(0.01)) and out["x"]["x3"]["level"] == quantize(0.03)
    assert out["x"]["x3"]["power_exponent"] == quantize(0.5) and out["x"]["x3"]["floor_level"] == quantize(0.001)
    assert out["x"]["x2"]["structure"] == "homoscedastic" and out["x"]["x2"]["level"] == quantize(0.05)
    ungrouped = sum(len(_coordinate_items_of(draw, j)) + 1 for j in ("0", "1", "2"))
    assert len(x) == ungrouped - (len(_coordinate_items_of(draw, "2")) - 1), "the model is not repeated"
    # models that differ only below the rounding are the same stated model
    draw["x"]["2"]["power_exponent"] = 0.5 * (1 + 1e-4)
    assert len(noise_items(draw, VARS)) == len(items)


def _coordinate_items_of(draw, key):  # type: ignore[no-untyped-def]
    from flash_ansr.data.noise_block import _coordinate_items
    return _coordinate_items(draw["x"][key], VARS)


@pytest.mark.parametrize("items", [
    [("<clean>", None), ("<gaussian>", None)],
    [("<proportional>", None), ("<gaussian>", None)],                      # the level is missing
    [("<proportional>", None), ("<student_t>", None), (None, 0.1)],        # the shape parameter is missing
    [("<proportional>", None), ("<gaussian>", None), (None, 0.1), ("<xnoise>", None)],
    [("<sideways>", None), ("<gaussian>", None), (None, 0.1)],
    [("<homoscedastic>", None), ("<lognormal>", None), (None, 0.1)],        # multiplicative: proportional only
    [("<homoscedastic>", None), ("<gaussian>", None), (None, 0.1), ("<xnoise>", None), ("x1", None),
     ("<input>", None), ("x2", None), (None, 0.5), ("<gaussian>", None), (None, 0.1)],   # inputs: no input structure
    [("<power>", None), ("<gaussian>", None), (None, 0.1)],                 # power's exponent is missing
    [("<homoscedastic>", None), ("<gaussian>", None), (None, 0.1), ("<xnoise>", None), ("x1", None), ("x2", None),
     ("<proportional>", None), ("<gaussian>", None), (None, 0.1)],          # a group of two with one level
    [("<homoscedastic>", None), ("<gaussian>", None), (None, 0.1), ("<xnoise>", None), ("x1", None), ("x1", None),
     ("<proportional>", None), ("<gaussian>", None), (None, 0.1), (None, 0.2)],   # an input twice in a group
    [("<homoscedastic>", None), ("<gaussian>", None), (None, 0.1), ("<xnoise>", None), ("x1", None),
     ("<proportional>", None), ("<gaussian>", None), (None, 0.1), ("x1", None), ("<homoscedastic>", None),
     ("<gaussian>", None), (None, 0.2)],                                     # an input in two groups
    [("<homoscedastic>", None), ("<gaussian>", None), (None, 0.1), ("<xnoise>", None), ("x1", None)],  # no model
])
def test_a_malformed_block_is_refused(items):
    with pytest.raises(ValueError, match="noise block"):
        parse_noise_items(items)


sd_noise = pytest.importorskip("symbolic_data.noise")
if not hasattr(sd_noise, "apply_noise_full"):
    pytest.skip("needs symbolic-data with the structure x shape noise model", allow_module_level=True)

NOISE = {
    "p_clean": 0.3,
    "level": [1.0e-3, 0.1],
    "structure": {"weights": {"homoscedastic": 0.4, "proportional": 0.3, "power": 0.1, "input": 0.1, "random": 0.1},
                  "power_exponent": [0.25, 0.75], "input_slope": [-1.5, 1.5], "random_log_sd": [0.25, 1.0],
                  "p_composed": 0.25},
    "shape": {"weights": {"gaussian": 0.5, "uniform": 0.05, "laplace": 0.1, "student_t": 0.1, "cauchy": 0.05,
                          "skew_normal": 0.1, "asymmetric_laplace": 0.05, "lognormal": 0.05},
              "student_t_df": [1.5, 30.0], "skew_normal_alpha": [2.0, 10.0], "asymmetric_laplace_kappa": [0.3333, 3.0]},
    "x": {"p_instance": 0.5, "columns": {"mean": 0.5, "concentration": 1.0}, "level": [1.0e-3, 0.1],
          "level_log_sd": 0.5, "p_shared_model": 0.5},
    "error_bars": {"styles": {"none": 0.62, "y_only": 0.13, "all": 0.20, "ragged": 0.05}, "p_ragged": 0.5},
    "outliers": {"p_instance": 0.2, "rate": [0.01, 0.1], "magnitude": [3.0, 3.0]},
}


@pytest.fixture(scope="module")
def tokenizer() -> Tokenizer:
    config = load_config(get_path("configs", "v24-template", "tokenizer.yaml"))
    config["special_tokens"] = list(config["special_tokens"]) + [t for t in NOISE_TOKENS
                                                                 if t not in config["special_tokens"]]
    return Tokenizer.from_config(config)


def _source(noise):  # type: ignore[no-untyped-def]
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
            "n_support_prior": {"name": "uniform", "kwargs": {"low": 12, "high": 16, "min_value": 12, "max_value": 16}},
        },
        "variables": VARS,
        "operator_weights": {"+": 10, "-": 10, "*": 10, "sin": 2},
    })
    catalog.skeletons = {("*", "<constant>", "x1"), ("+", "<constant>", "*", "<constant>", "x2")}
    catalog.skeleton_codes = catalog.compile_codes()
    return ProblemSource({"catalog": catalog, "sampling": {"n_support": "prior", "n_validation": 0, "noise": noise}})


def _batches(tokenizer, steps=3, batch_size=16, **kw):  # type: ignore[no-untyped-def]
    with FlashANSRDataset(source=_source(NOISE), tokenizer=tokenizer, padding="zero", target_dialect="tagged",
                          **kw) as dataset:
        for batch in dataset.iterate(steps=steps, batch_size=batch_size):
            yield dataset.collate(batch, device=torch.device("cpu"))


def _block(tokens, numeric, start):  # type: ignore[no-untyped-def]
    """The items between <noise> at ``start`` and </noise>, decoding ieee754 spans and compact floats."""
    items, k = [], start + 1
    while tokens[k] != "</noise>":
        if tokens[k] == "<ieee754>":
            items.append((None, byte_tokens_to_float64(tokens[k + 1:k + 1 + IEEE754_N_BYTES])))
            assert tokens[k + 1 + IEEE754_N_BYTES] == "</ieee754>"
            k += IEEE754_N_BYTES + 2
        elif tokens[k] == "<float>":
            items.append((None, float(numeric[k])))
            k += 1
        else:
            items.append((tokens[k], None))
            k += 1
    return items, k


def _rows(batch, tokenizer):  # type: ignore[no-untyped-def]
    vocab = list(tokenizer.vocab)
    for row in range(batch["input_ids"].shape[0]):
        yield row, [vocab[i] for i in batch["input_ids"][row].tolist()]


def test_a_hypothesized_block_follows_the_licence_and_is_the_models_to_write(tokenizer):
    seen = set()
    for batch in _batches(tokenizer, noise_block={"p_present": 0.0, "p_hypothesize": 1.0}):
        for row, tokens in _rows(batch, tokenizer):
            assert tokens[1:3] == [HYPOTHESIS_TOKEN, "<noise>"]
            items, end = _block(tokens, batch["input_num"][row, :, 0].tolist(), 2)
            assert items == [(i["token"], i["value"]) for i in batch["noise_block_items"][row]], \
                "the block states the draw"
            mask, segments = batch["task_mask"][row].tolist(), batch["task_segments"][row].tolist()
            assert mask[1] and not any(mask[2:end + 1]), "the licence is given; the whole block carries loss"
            assert set(segments[2:end + 1]) == {5}
            seen.add(parse_noise_items(items).get("structure", "clean"))
    assert {"clean", "homoscedastic", "proportional"} <= seen


def test_a_prompted_block_is_compact_and_given(tokenizer):
    n = 0
    for batch in _batches(tokenizer, noise_block={"p_present": 1.0, "p_hypothesize": 0.0}):
        for row, tokens in _rows(batch, tokenizer):
            assert tokens[1] == "<noise>" and HYPOTHESIS_TOKEN not in tokens
            items, end = _block(tokens, batch["input_num"][row, :, 0].tolist(), 1)
            assert "<ieee754>" not in tokens[1:end + 1], "stated values are compact <float>s"
            assert items == [(i["token"], i["value"]) for i in batch["noise_block_items"][row]]
            assert all(batch["task_mask"][row].tolist()[1:end + 1]), "stated by the caller: no loss"
            n += 1
    assert n > 0


def test_with_complexity_also_hypothesized_one_licence_opens_noise_then_complexity(tokenizer):
    tok_cfg = load_config(get_path("configs", "v24-template", "tokenizer.yaml"))
    assert HYPOTHESIS_TOKEN in tok_cfg["special_tokens"]
    for batch in _batches(tokenizer, steps=1, noise_block={"p_present": 0.0, "p_hypothesize": 1.0},
                          complexity_block={"p_present": 0.0, "p_hypothesize": 1.0}):
        for row, tokens in _rows(batch, tokenizer):
            assert tokens.count(HYPOTHESIS_TOKEN) == 1 and tokens[1:3] == [HYPOTHESIS_TOKEN, "<noise>"]
            _, end = _block(tokens, batch["input_num"][row, :, 0].tolist(), 2)
            assert tokens[end + 1] == "<complexity>"


def test_the_block_needs_the_new_noise_model_and_its_tokens(tokenizer):
    legacy = {"p_clean": 0.3, "types": {"additive": 1.0}, "level": [0.01, 0.1],
              "outliers": {"p_instance": 0.0, "rate": [0.01, 0.1], "magnitude": [3.0, 3.0]}}
    with pytest.raises(ValueError, match="structure x shape"):
        FlashANSRDataset(source=_source(legacy), tokenizer=tokenizer, padding="zero", target_dialect="tagged",
                         noise_block={"p_present": 0.1, "p_hypothesize": 0.1})
    plain = Tokenizer.from_config(load_config(get_path("configs", "v24-template", "tokenizer.yaml")))
    with pytest.raises(ValueError, match="tokens in the tokenizer"):
        FlashANSRDataset(source=_source(copy.deepcopy(NOISE)), tokenizer=plain, padding="zero",
                         target_dialect="tagged", noise_block={"p_present": 0.1, "p_hypothesize": 0.1})
    assert math.isfinite(quantize(1.0))


def _noise_of(batch, row):  # type: ignore[no-untyped-def]
    return parse_noise_items([(i["token"], i["value"]) for i in batch["noise_block_items"][row]])


def _shown(batch, row):  # type: ignore[no-untyped-def]
    """The variables whose column carries values in this row (used or distractor; zeroed ones carry none)."""
    return {v for k, v in enumerate(VARS) if float(batch["x_tensors"][row, :, k].abs().sum()) > 0.0}


def test_noise_falls_on_visible_columns_alike_used_or_distractor(tokenizer):
    # The source asks the stream which columns it will show before drawing the noise: errors in x and y's input
    # structure land on used and distractor columns alike, never on a zeroed one.
    raw = copy.deepcopy(NOISE)
    raw["x"]["p_instance"], raw["p_clean"] = 1.0, 0.0
    noisy_used, noisy_distractor, n_used, n_distractor = 0, 0, 0, 0
    with FlashANSRDataset(source=_source(raw), tokenizer=tokenizer, padding="zero", target_dialect="tagged",
                          noise_block={"p_present": 1.0, "p_hypothesize": 0.0},
                          distractor_block={"p_instance": 1.0, "p_continue": 1.0}) as dataset:
        for batch in dataset.iterate(steps=6, batch_size=16):
            batch = dataset.collate(batch, device=torch.device("cpu"))
            for row in range(batch["input_ids"].shape[0]):
                block = _noise_of(batch, row)
                if block.get("type") == "clean":
                    continue
                distractors = set((batch["distractors"][row] or {}).get("columns", []))
                visible = _shown(batch, row)
                used = visible - distractors
                assert set(block["x"]) <= visible, (block["x"], visible)
                if block["structure"] == "input":
                    assert block["input_column"] in visible
                n_used, n_distractor = n_used + len(used), n_distractor + len(distractors)
                noisy_used += len(set(block["x"]) & used)
                noisy_distractor += len(set(block["x"]) & distractors)
    assert n_distractor > 0 and noisy_distractor > 0, "distractors carry errors in x too"
    rate_used, rate_distractor = noisy_used / n_used, noisy_distractor / n_distractor
    assert abs(rate_used - rate_distractor) < 0.2, (rate_used, rate_distractor)


def test_no_residual_block_when_the_laws_inputs_carry_errors(tokenizer):
    raw = copy.deepcopy(NOISE)
    raw["x"]["p_instance"], raw["p_clean"] = 0.5, 0.0
    seen_x, seen_clean_x_residual = 0, 0
    with FlashANSRDataset(source=_source(raw), tokenizer=tokenizer, padding="zero", target_dialect="tagged",
                          noise_block={"p_present": 1.0, "p_hypothesize": 0.0},
                          residual_block={"p_present": 1.0, "p_conditional": 0.5, "min_n_support": 1}) as dataset:
        for batch in dataset.iterate(steps=4, batch_size=16):
            batch = dataset.collate(batch, device=torch.device("cpu"))
            for row in range(batch["input_ids"].shape[0]):
                block = _noise_of(batch, row)
                on_law = bool(set(block.get("x", {})) & _shown(batch, row))
                seen_x += on_law
                if on_law:
                    assert batch["predict_residual"][row] is None, "y_obs - f(x_true) is not computable from x_obs"
                else:
                    seen_clean_x_residual += batch["predict_residual"][row] is not None
    assert seen_x > 0 and seen_clean_x_residual > 0


def test_block_metadata_is_one_arrow_type(tokenizer):
    datasets = pytest.importorskip("datasets")
    batch = next(_batches(tokenizer, steps=1, noise_block={"p_present": 1.0, "p_hypothesize": 0.0}))
    rows = [{"noise_block_items": items} for items in batch["noise_block_items"]]
    table = datasets.Dataset.from_list(rows)
    assert table[0]["noise_block_items"] == rows[0]["noise_block_items"]


def test_the_rehearsal_tokenizer_has_every_registry_token():
    from symbolic_data.noise_registry import SHAPES, STRUCTURES
    tokens = load_config(get_path("configs", "v25.0-T8.3-rehearsal-120M", "tokenizer.yaml"))["special_tokens"]
    assert {f"<{name}>" for name in (*STRUCTURES, *SHAPES)} <= set(NOISE_TOKENS) <= set(tokens)
