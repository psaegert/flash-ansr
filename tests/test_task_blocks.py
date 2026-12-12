"""The task block end-to-end: the stated <complexity> block (exact, spread and range forms on the numeric
channel), its task segments and CE splits, and the task_mask loss discipline (a stated block is pure context)."""
import numpy as np
import pytest
import torch

from flash_ansr import FlashANSRDataset, get_path
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.train.train import Trainer
from flash_ansr.utils.config_io import load_config

COMPLEXITY_FLOAT = {"p_present": 1.0}


@pytest.fixture(scope="module")
def tokenizer() -> Tokenizer:
    """The test vocabulary without <range>, the token only a complexity range needs."""
    config = load_config(get_path("configs", "test", "tokenizer.yaml"))
    config["special_tokens"] = [token for token in config["special_tokens"] if token != "<range>"]
    return Tokenizer.from_config(config)


@pytest.fixture(scope="module")
def engine():  # type: ignore[no-untyped-def]
    from simplipy import SimpliPyEngine
    return SimpliPyEngine.load("base", install=True)


def _source():  # type: ignore[no-untyped-def]
    from symbolic_data import ProblemSource
    from symbolic_data.generative import LampleChartonCatalog

    catalog = LampleChartonCatalog.from_config({
        "type": "lample_charton",
        "simplipy_engine": "base",
        "holdout_pools": [],
        "sample_strategy": {
            "n_operator_distribution": "length_proportional",
            "min_operators": 1, "max_operators": 6, "power": 1,
            "max_length": 21, "max_tries": 1, "independent_dimensions": True,
        },
        "allow_nan": False,
        "simplify": True,
        "literal_prior": {"name": "normal", "kwargs": {"loc": 0, "scale": 5}},
        "support_sampler": {
            "support_prior": {"name": "uniform", "kwargs": {"low": -5, "high": 5, "min_value": -5, "max_value": 5}},
            "n_support_prior": {"name": "uniform", "kwargs": {"low": 12, "high": 16, "min_value": 12, "max_value": 16}},
        },
        "variables": ["x1", "x2", "x3"],
        "operator_weights": {"+": 10, "-": 10, "*": 10, "sin": 2},
    })
    catalog.skeletons = {
        ("*", "<constant>", "x1"),
        ("+", "<constant>", "*", "<constant>", "x2"),
        ("+", "*", "<constant>", "x1", "*", "<constant>", "sin", "x2"),
    }
    catalog.skeleton_codes = catalog.compile_codes()
    return ProblemSource({"catalog": catalog,
                          "sampling": {"n_support": "prior", "n_validation": 0, "noise": 0.0}})


def _iterate(tokenizer, steps=2, batch_size=8, **blocks):  # type: ignore[no-untyped-def]
    with FlashANSRDataset(source=_source(), tokenizer=tokenizer, padding="zero",
                          target_dialect="tagged", **blocks) as dataset:
        for batch in dataset.iterate(steps=steps, batch_size=batch_size):
            yield dataset.collate(batch, device=torch.device("cpu"))


def _rows(batch, tokenizer):  # type: ignore[no-untyped-def]
    vocab = list(tokenizer.vocab)
    for row in range(batch["input_ids"].shape[0]):
        ids = batch["input_ids"][row].tolist()
        tokens = [vocab[i] for i in ids]
        yield row, tokens


def test_complexity_float_block_rides_the_numeric_channel(tokenizer) -> None:  # type: ignore[no-untyped-def]
    for batch in _iterate(tokenizer, complexity_block=COMPLEXITY_FLOAT):
        for row, tokens in _rows(batch, tokenizer):
            assert tokens[1:4] == ["<complexity>", "<float>", "</complexity>"]
            assert batch["complexity_variant"][row] == "float"
            value = float(batch["input_num"][row, 2, 0])
            assert value == float(batch["complexity_mu"][row])
            assert all(batch["task_mask"][row][1:4].tolist()), \
                "the summary variant is pure context: no loss anywhere in the block"


def test_task_mask_shifted_label_application() -> None:
    trainer = object.__new__(Trainer)
    trainer.device = torch.device("cpu")
    trainer.metrics_ignore_index = 0
    input_ids = torch.tensor([[1, 5, 6, 7, 8, 2]])
    labels = input_ids.clone()[..., 1:]
    task_mask = torch.tensor([[False, True, False, True, False, False]])
    batch = {"task_mask": task_mask, "labels": labels}
    trainer._apply_task_mask(batch)
    assert batch["labels"].tolist() == [[0, 6, 0, 8, 2]]


def test_without_block_configs_the_batch_surface_is_unchanged(tokenizer) -> None:  # type: ignore[no-untyped-def]
    for batch in _iterate(tokenizer):
        for key in ("task_mask", "complexity_mu", "complexity_variant"):
            assert key not in batch


def test_complexity_prefix_for_generation(tokenizer, engine) -> None:  # type: ignore[no-untyped-def]
    from flash_ansr.model.flash_ansr_model import FlashANSRModel
    cfg = load_config(get_path("configs", "test", "model.yaml"))
    kwargs = {k: v for k, v in cfg.items() if k not in ("simplipy_engine", "tokenizer")}
    model = FlashANSRModel(simplipy_engine=engine, tokenizer=tokenizer, **kwargs)

    # A STATED complexity is compact, and the prompt runs to <expression>: generation starts at the body.
    tokens, numeric = model.complexity_prefix(76000)
    names = [tokenizer.vocab[i] for i in tokens]
    assert names == ["<bos>", "<complexity>", "<float>", "</complexity>", "<expression>"]
    assert numeric[2] == 76000.0 and all(np.isnan(v) for i, v in enumerate(numeric) if i != 2)

    with pytest.raises(ValueError, match="give mu="):
        model.complexity_prefix()


def test_task_segments_label_the_blocks(tokenizer) -> None:  # type: ignore[no-untyped-def]
    for batch in _iterate(tokenizer, complexity_block=COMPLEXITY_FLOAT):
        assert batch["task_segments"].dtype == torch.long
        for row, tokens in _rows(batch, tokenizer):
            segments = batch["task_segments"][row].tolist()
            for position, token in enumerate(tokens):
                if token == "<pad>":
                    break
                inside_complexity = "<complexity>" in tokens[:position + 1] and "</complexity>" not in tokens[:position]
                expected = 1 if inside_complexity else 0
                assert segments[position] == expected, (position, token)


def test_per_task_ce_splits_by_segment() -> None:
    from flash_ansr.train.train import _per_task_ce
    torch.manual_seed(0)
    logits = torch.randn(1, 6, 10)
    #                 labels for positions 1..5 of the input; 9 = ignore_index
    labels = torch.tensor([[4, 9, 5, 6, 7]])
    segments = torch.tensor([[0, 0, 1, 1, 1, 0]])   # aligned with input positions 0..5
    # every segment comes back as (sum, count) device tensors; the trainer drops the zero counts
    parts = {name: (float(ce_sum), int(count)) for name, (ce_sum, count) in
             _per_task_ce(logits, labels, segments, ignore_index=9).items() if int(count) > 0}
    assert set(parts) == {"expression", "complexity"}
    # labels sit at input positions 1..5; position 2 is ignore_index. Valid: pos 1 (seg 0),
    # pos 3 and pos 4 (seg 1), pos 5 (seg 0).
    assert parts["expression"][1] == 2
    assert parts["complexity"][1] == 2
    assert sum(count for _, count in parts.values()) == 4


def test_ce_split_metrics_cross_tasks_with_conditioning(tokenizer) -> None:  # type: ignore[no-untyped-def]
    from flash_ansr.train.train import _ce_split_metrics

    with FlashANSRDataset(source=_source(), tokenizer=tokenizer, padding="zero",
                          target_dialect="tagged",
                          condition_dropout=0.5,
                          complexity_block={"p_present": 0.5}) as ds:
        for batch in ds.iterate(steps=1, batch_size=32):
            batch = ds.collate(batch, device=torch.device("cpu"))
            batch["labels"] = batch["input_ids"].clone()[..., 1:]
            vocab_size = len(tokenizer)
            torch.manual_seed(0)
            logits = torch.randn(batch["input_ids"].shape[0], batch["input_ids"].shape[1], vocab_size)
            parts = _ce_split_metrics(batch, logits, ignore_index=tokenizer["<pad>"])

            # with 32 instances at these priors every split should occur
            expected = {"expression/data_cond", "expression/data_uncond",
                        "expression/complexity_present", "expression/complexity_absent",
                        "complexity/data_cond"}
            assert expected <= set(parts), sorted(parts)
            # the two data-conditioning expression splits partition the expression tokens
            cond, uncond = parts["expression/data_cond"], parts["expression/data_uncond"]
            n_expression = int(((batch["task_segments"][..., 1:] == 0)
                                & (batch["labels"] != tokenizer["<pad>"])).sum())
            assert cond[1] + uncond[1] == n_expression


def test_ce_split_anchor_is_the_cross_arm_common_ground(tokenizer) -> None:  # type: ignore[no-untyped-def]
    from flash_ansr.train.train import _ce_split_metrics

    with FlashANSRDataset(source=_source(), tokenizer=tokenizer, padding="zero",
                          target_dialect="tagged",
                          condition_dropout=0.5,
                          complexity_block={"p_present": 0.5}) as ds:
        for batch in ds.iterate(steps=1, batch_size=32):
            batch = ds.collate(batch, device=torch.device("cpu"))
            batch["labels"] = batch["input_ids"].clone()[..., 1:]
            torch.manual_seed(0)
            logits = torch.randn(batch["input_ids"].shape[0], batch["input_ids"].shape[1], len(tokenizer))
            parts = _ce_split_metrics(batch, logits, ignore_index=tokenizer["<pad>"])
            assert "expression/anchor" in parts
            # the definition, recomputed independently: no stated complexity
            qualifies = [variant is None for variant in batch["complexity_variant"]]
            seg = batch["task_segments"][..., 1:]
            valid = batch["labels"] != tokenizer["<pad>"]
            expected_n = int((valid & (seg == 0) & torch.tensor(qualifies)[:, None]).sum())
            assert parts["expression/anchor"][1] == expected_n
            assert expected_n <= int((valid & (seg == 0)).sum())


def test_ce_split_anchor_exists_in_base_shaped_batches() -> None:
    # No task blocks at all -- no task_segments key, no block metadata. The anchor must
    # still be emitted so base arms carry the common-ground curve, and it must cover the
    # whole batch: every position is expression, every instance qualifies.
    from flash_ansr.train.train import _ce_split_metrics

    labels = torch.tensor([[4, 9, 5], [6, 7, 9]])
    torch.manual_seed(0)
    logits = torch.randn(2, 4, 10)
    parts = _ce_split_metrics({"labels": labels}, logits, ignore_index=9)
    assert "expression/anchor" in parts
    assert parts["expression/anchor"][1] == int((labels != 9).sum())


# A mean and a spread for the stated complexity (owner rulings 2026-11-13): sigma log-normal in mu units.
COMPLEXITY_SPREAD = {"p_present": 1.0, "spread": {"median": 20000.0, "log_sd": 1.0}}


def test_a_stated_complexity_can_carry_a_spread(tokenizer) -> None:  # type: ignore[no-untyped-def]
    log_ratios, standardized = [], []
    for batch in _iterate(tokenizer, steps=4, batch_size=16, complexity_block=COMPLEXITY_SPREAD):
        for row, tokens in _rows(batch, tokenizer):
            assert tokens[1:5] == ["<complexity>", "<float>", "<float>", "</complexity>"]
            assert batch["complexity_variant"][row] == "spread"
            stated, sigma = float(batch["input_num"][row, 2, 0]), float(batch["input_num"][row, 3, 0])
            assert stated == batch["complexity_stated"][row] and sigma == batch["complexity_sigma"][row]
            assert sigma > 0
            assert all(batch["task_mask"][row][1:5].tolist()), "a stated block is pure context"
            log_ratios.append(np.log(sigma / 20000.0))
            standardized.append((stated - float(batch["complexity_mu"][row])) / sigma)
    # 64 draws: log(sigma / median) ~ N(0, 1) and (stated - mu) / sigma ~ N(0, 1)
    for values in (np.asarray(log_ratios), np.asarray(standardized)):
        assert abs(values.mean()) < 0.4 and 0.65 < values.std() < 1.35


@pytest.mark.parametrize("spread", [{"median": 20000.0}, {"median": -1.0, "log_sd": 1.0},
                                    {"median": 20000.0, "log_sd": 1.0, "max": 1e6}])
def test_the_spread_prior_is_pinned_explicitly(tokenizer, spread) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="spread"):
        FlashANSRDataset(source=_source(), tokenizer=tokenizer, padding="zero", target_dialect="tagged",
                         complexity_block={"p_present": 1.0, "spread": spread})


def test_generation_prompts_state_a_spread(tokenizer, engine) -> None:  # type: ignore[no-untyped-def]
    from flash_ansr.model.flash_ansr_model import FlashANSRModel
    from flash_ansr.preprocessing.prompt_serialization import PromptSerializer
    cfg = load_config(get_path("configs", "test", "model.yaml"))
    kwargs = {k: v for k, v in cfg.items() if k not in ("simplipy_engine", "tokenizer")}
    model = FlashANSRModel(simplipy_engine=engine, tokenizer=tokenizer, **kwargs)
    tokens, numeric = model.complexity_prefix(150000, sigma=20000)
    assert [tokenizer.vocab[i] for i in tokens] == [
        "<bos>", "<complexity>", "<float>", "<float>", "</complexity>", "<expression>"]
    assert numeric[2:4] == [150000.0, 20000.0]
    with pytest.raises(ValueError, match="mu as well"):
        model.complexity_prefix(sigma=20000)
    serialized = PromptSerializer(tokenizer).serialize_prompt_prefix(complexity=(150000, 20000))
    assert [tokenizer.vocab[i] for i in serialized["input_ids"]] == [
        "<bos>", "<complexity>", "<float>", "<float>", "</complexity>", "<expression>"]
    assert list(serialized["input_num"][2:4]) == [150000.0, 20000.0]


# Three stated forms (owner 2026-12-05): exact, (mean, spread) and a [lower, upper] range behind a <range> marker.
COMPLEXITY_FORMS = {"p_present": 1.0, "forms": {"exact": 1, "spread": 1, "bounds": 1},
                    "spread": {"median": 20000.0, "log_sd": 1.0}, "bounds": {"median": 20000.0, "log_sd": 1.0}}


@pytest.fixture(scope="module")
def range_tokenizer() -> Tokenizer:
    return Tokenizer.from_config(load_config(get_path("configs", "test", "tokenizer.yaml")))


def test_a_stated_complexity_comes_in_three_forms_and_a_range_contains_mu(range_tokenizer) -> None:  # type: ignore[no-untyped-def]
    seen, positions = set(), []
    for batch in _iterate(range_tokenizer, steps=6, batch_size=16, complexity_block=COMPLEXITY_FORMS):
        for row, tokens in _rows(batch, range_tokenizer):
            variant = batch["complexity_variant"][row]
            seen.add(variant)
            if variant == "bounds":
                assert tokens[1:6] == ["<complexity>", "<range>", "<float>", "<float>", "</complexity>"]
                low, high = float(batch["input_num"][row, 3, 0]), float(batch["input_num"][row, 4, 0])
                assert low == batch["complexity_low"][row] and high == batch["complexity_high"][row]
                mu = float(batch["complexity_mu"][row])
                assert 0.0 <= low <= mu <= high
                assert all(batch["task_mask"][row][1:6].tolist()), "a stated block is pure context"
                if low > 0.0:
                    positions.append((mu - low) / (high - low))
            elif variant == "spread":
                assert tokens[1:5] == ["<complexity>", "<float>", "<float>", "</complexity>"]
            else:
                assert variant == "float" and tokens[1:4] == ["<complexity>", "<float>", "</complexity>"]
    assert seen == {"float", "spread", "bounds"}
    # mu sits uniformly inside an unclipped range
    assert len(positions) >= 5 and 0.15 < float(np.mean(positions)) < 0.85


def test_a_range_needs_the_range_token(tokenizer) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="<range>"):
        FlashANSRDataset(source=_source(), tokenizer=tokenizer, padding="zero", target_dialect="tagged",
                         complexity_block=COMPLEXITY_FORMS)


def test_generation_prompts_state_a_range(range_tokenizer) -> None:  # type: ignore[no-untyped-def]
    from flash_ansr.preprocessing.prompt_serialization import PromptSerializer
    serialized = PromptSerializer(range_tokenizer).serialize_prompt_prefix(complexity={"low": 1e4, "high": 5e4})
    assert [range_tokenizer.vocab[i] for i in serialized["input_ids"]] == [
        "<bos>", "<complexity>", "<range>", "<float>", "<float>", "</complexity>", "<expression>"]
    assert list(serialized["input_num"][3:5]) == [1e4, 5e4]
