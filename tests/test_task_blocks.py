"""v24 task blocks end-to-end: the <complexity> block (nibbles / <float> summary), the
<predict_y> block (unconditional / conditional placement, clean-holdout semantics), and
the task_mask loss discipline (harness owns the grammar, model owns nibbles + closers)."""
import numpy as np
import pytest
import torch

from flash_ansr import FlashANSRDataset, get_path
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.data.serialization import HYPOTHESIS_TOKEN
from flash_ansr.utils.numeric import NUMERIC_DTYPE_NP
from flash_ansr.train.train import Trainer
from flash_ansr.utils.config_io import load_config
from flash_ansr.utils.ieee754 import IEEE754_N_BYTES, byte_tokens_to_float64

COMPLEXITY_FLOAT = {"p_present": 1.0, "p_hypothesize": 0.0}
PREDICT_A = {"p_present": 1.0, "p_conditional": 0.0, "min_n_support": 1}
PREDICT_B = {"p_present": 1.0, "p_conditional": 1.0, "min_n_support": 1}


@pytest.fixture(scope="module")
def tokenizer() -> Tokenizer:
    return Tokenizer.from_config(load_config(get_path("configs", "v24-template", "tokenizer.yaml")))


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


def test_predict_y_unconditional_before_expression(tokenizer) -> None:  # type: ignore[no-untyped-def]
    for batch in _iterate(tokenizer, predict_y_block=PREDICT_A):
        for row, tokens in _rows(batch, tokenizer):
            draw = batch["predict_y"][row]
            assert draw is not None and draw["conditional"] is False
            assert tokens[1:3] == ["<predict_y>", "<point>"]
            n_dims = len(draw["x"])
            assert tokens[3:3 + n_dims] == ["<float>"] * n_dims
            for k in range(n_dims):
                # The x coordinate rides the numeric channel EXACTLY as drawn: no
                # narrowing anywhere between the generator and the batch.
                assert float(batch["input_num"][row, 3 + k, 0]) == pytest.approx(
                    float(draw["x"][k]), rel=0, abs=0)
            tail = tokens[3 + n_dims:3 + n_dims + 2]
            assert tail == ["</point>", "<ieee754>"]
            nibbles = tokens[5 + n_dims:5 + n_dims + IEEE754_N_BYTES]
            assert byte_tokens_to_float64(nibbles) == draw["y"]
            assert tokens[5 + n_dims + IEEE754_N_BYTES:8 + n_dims + IEEE754_N_BYTES] == \
                ["</ieee754>", "</predict_y>", "<expression>"]
            # the held-out point is REMOVED from the encoder set (prior-exact holdout)
            n = int(batch["data_attn_mask"][row].sum())
            assert batch["n_support"][row] == n
            x_rows = batch["x_tensors"][row, :n, :n_dims].numpy()
            x_star = np.asarray(draw["x"], dtype=NUMERIC_DTYPE_NP)
            assert not np.any(np.all(x_rows == x_star, axis=1)), "holdout row must not be in the input set"


def test_predict_y_conditional_after_expression(tokenizer) -> None:  # type: ignore[no-untyped-def]
    for batch in _iterate(tokenizer, predict_y_block=PREDICT_B):
        for row, tokens in _rows(batch, tokenizer):
            draw = batch["predict_y"][row]
            assert draw is not None and draw["conditional"] is True
            assert tokens[1] == "<expression>"
            end = tokens.index("</expression>")
            assert tokens[end + 1] == "<predict_y>"
            eos = tokens.index("<eos>")
            assert tokens[eos - 1] == "</predict_y>"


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
        for key in ("task_mask", "complexity_mu", "complexity_variant", "predict_y"):
            assert key not in batch


def test_complexity_prefix_for_generation(tokenizer, engine) -> None:  # type: ignore[no-untyped-def]
    from flash_ansr.model.flash_ansr_model import FlashANSRModel
    cfg = load_config(get_path("configs", "test", "model.yaml"))
    kwargs = {k: v for k, v in cfg.items() if k not in ("simplipy_engine", "tokenizer")}
    model = FlashANSRModel(simplipy_engine=engine, tokenizer=tokenizer, **kwargs)

    # A STATED complexity is compact, and with no <hypothesize> the prompt runs to
    # <expression>: generation starts at the body (owner ruling 2026-08-27).
    tokens, numeric = model.complexity_prefix(76000)
    names = [tokenizer.vocab[i] for i in tokens]
    assert names == ["<bos>", "<complexity>", "<float>", "</complexity>", "<expression>"]
    assert numeric[2] == 76000.0 and all(np.isnan(v) for i, v in enumerate(numeric) if i != 2)

    with pytest.raises(ValueError, match="at least one"):
        model.complexity_prefix()


def test_task_segments_label_the_blocks(tokenizer) -> None:  # type: ignore[no-untyped-def]
    for batch in _iterate(tokenizer, complexity_block=COMPLEXITY_FLOAT, predict_y_block=PREDICT_A):
        assert batch["task_segments"].dtype == torch.long
        for row, tokens in _rows(batch, tokenizer):
            segments = batch["task_segments"][row].tolist()
            for position, token in enumerate(tokens):
                if token == "<pad>":
                    break
                inside_complexity = "<complexity>" in tokens[:position + 1] and "</complexity>" not in tokens[:position]
                inside_predict = "<predict_y>" in tokens[:position + 1] and "</predict_y>" not in tokens[:position]
                expected = 1 if inside_complexity else 2 if inside_predict else 0
                assert segments[position] == expected, (position, token)


def test_per_task_ce_splits_by_segment() -> None:
    from flash_ansr.train.train import _per_task_ce
    torch.manual_seed(0)
    logits = torch.randn(1, 6, 10)
    #                 labels for positions 1..5 of the input; 9 = ignore_index
    labels = torch.tensor([[4, 9, 5, 6, 7]])
    segments = torch.tensor([[0, 0, 1, 1, 2, 0]])   # aligned with input positions 0..5
    # every segment comes back as (sum, count) device tensors; the trainer drops the zero counts
    parts = {name: (float(ce_sum), int(count)) for name, (ce_sum, count) in
             _per_task_ce(logits, labels, segments, ignore_index=9).items() if int(count) > 0}
    assert set(parts) == {"expression", "complexity", "predict_y"}
    # labels sit at input positions 1..5; position 2 is ignore_index. Valid: pos 1 (seg 0),
    # pos 3 (seg 1), pos 4 (seg 2), pos 5 (seg 0).
    assert parts["expression"][1] == 2
    assert parts["complexity"][1] == 1
    assert parts["predict_y"][1] == 1
    assert sum(count for _, count in parts.values()) == 4


def test_ce_split_metrics_cross_tasks_with_conditioning(tokenizer) -> None:  # type: ignore[no-untyped-def]
    from flash_ansr.train.train import _ce_split_metrics

    with FlashANSRDataset(source=_source(), tokenizer=tokenizer, padding="zero",
                          target_dialect="tagged",
                          condition_dropout=0.5,
                          complexity_block={"p_present": 0.5, "p_hypothesize": 0.0},
                          predict_y_block={"p_present": 1.0, "p_conditional": 0.5, "min_n_support": 1}) as ds:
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
                        "complexity/data_cond", "predict_y/conditional", "predict_y/unconditional"}
            assert expected <= set(parts), sorted(parts)
            # the two data-conditioning expression splits partition the expression tokens
            cond, uncond = parts["expression/data_cond"], parts["expression/data_uncond"]
            n_expression = int(((batch["task_segments"][..., 1:] == 0)
                                & (batch["labels"] != tokenizer["<pad>"])).sum())
            assert cond[1] + uncond[1] == n_expression
            # predict_y splits partition the predict_y tokens
            n_predict = int(((batch["task_segments"][..., 1:] == 2)
                             & (batch["labels"] != tokenizer["<pad>"])).sum())
            assert parts["predict_y/conditional"][1] + parts["predict_y/unconditional"][1] == n_predict
            # An unconditioned instance DOES carry predict_y, but only in the SUFFIX placement:
            # with the expression in scope the task is function evaluation, which is well posed.
            # The prefix placement there would be nulled memory AND no expression -- nothing to
            # condition on -- so the gate pins rather than drops (owner ruling 2026-08-26).
            n_uncond_blocks = 0
            for row, draw in enumerate(batch["predict_y"]):
                if draw is not None and not bool(batch["condition_mask"][row]):
                    n_uncond_blocks += 1
                    assert draw["conditional"] is True, (
                        "an unconditioned instance must take the suffix placement")
            # p_present=1.0 with condition_dropout=0.5 over 32 rows: vacuous pass is not credible.
            assert n_uncond_blocks > 0, "no unconditioned instance carried a block to check"


HYPOTHESIS_ONLY = {"p_present": 0.0, "p_hypothesize": 1.0}


def test_hypothesis_mode_supervises_the_whole_block_after_the_flag(tokenizer, engine) -> None:  # type: ignore[no-untyped-def]
    for batch in _iterate(tokenizer, complexity_block=HYPOTHESIS_ONLY):
        for row, tokens in _rows(batch, tokenizer):
            assert tokens[:4] == ["<bos>", "<hypothesize>", "<complexity>", "<ieee754>"]
            assert batch["complexity_variant"][row] == "hypothesis"
            nibbles = tokens[4:4 + IEEE754_N_BYTES]
            mu = batch["complexity_mu"][row]
            assert byte_tokens_to_float64(nibbles) == float(mu)
            assert mu == engine.complexity(list(batch["skeleton"][row]))
            mask = batch["task_mask"][row].tolist()
            assert mask[1], "the flag itself is NEVER supervised (harness-only)"
            block_end = 4 + IEEE754_N_BYTES + 2   # through </ieee754> </complexity>
            assert not any(mask[2:block_end]), \
                "opener, selector, nibbles and closers are the model's own hypothesis: all supervised"


def test_hypothesis_config_validation(tokenizer) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="exceed"):
        FlashANSRDataset(source=_source(), tokenizer=tokenizer, padding="zero",
                         target_dialect="tagged",
                         complexity_block={"p_present": 0.6, "p_hypothesize": 0.6})
    with pytest.raises(ValueError, match="p_hypothesize"):
        FlashANSRDataset(source=_source(), tokenizer=tokenizer, padding="zero",
                         target_dialect="tagged",
                         complexity_block={"p_present": 1.0})  # missing key
    # A vocabulary WITHOUT the flag, built here rather than borrowed from a historical run
    # config: the fixture's job is to lack <hypothesize>, and pinning that to a config that
    # exists for other reasons couples this test to decisions it has no stake in.
    flagless = load_config(get_path("configs", "v24-template", "tokenizer.yaml"))
    flagless["special_tokens"] = [t for t in flagless["special_tokens"] if t != HYPOTHESIS_TOKEN]
    old_tokenizer = Tokenizer.from_config(flagless)
    assert HYPOTHESIS_TOKEN not in old_tokenizer
    with pytest.raises(ValueError, match="hypothesize"):
        FlashANSRDataset(source=_source(), tokenizer=old_tokenizer, padding="zero",
                         target_dialect="tagged",
                         complexity_block=HYPOTHESIS_ONLY)


def test_complexity_prefix_hypothesize_mode(tokenizer, engine) -> None:  # type: ignore[no-untyped-def]
    from flash_ansr.model.flash_ansr_model import FlashANSRModel
    cfg = load_config(get_path("configs", "test", "model.yaml"))
    kwargs = {k: v for k, v in cfg.items() if k not in ("simplipy_engine", "tokenizer")}
    model = FlashANSRModel(simplipy_engine=engine, tokenizer=tokenizer, **kwargs)
    tokens, numeric = model.complexity_prefix(hypothesize=True)
    # The prompt STOPS at the boundary: past it the model opens its own blocks, and it
    # opens <expression> itself rather than being handed it.
    assert [tokenizer.vocab[i] for i in tokens] == ["<bos>", "<hypothesize>"]
    assert all(np.isnan(v) for v in numeric)

    # mu and hypothesize COMPOSE now: state what you know, hypothesize the rest. The
    # stated block sits BEFORE the boundary and is compact.
    tokens, numeric = model.complexity_prefix(42.0, hypothesize=True)
    assert [tokenizer.vocab[i] for i in tokens] == [
        "<bos>", "<complexity>", "<float>", "</complexity>", "<hypothesize>"]
    assert numeric[2] == 42.0


def test_ce_split_anchor_is_the_cross_arm_common_ground(tokenizer) -> None:  # type: ignore[no-untyped-def]
    from flash_ansr.train.train import _ce_split_metrics

    with FlashANSRDataset(source=_source(), tokenizer=tokenizer, padding="zero",
                          target_dialect="tagged",
                          condition_dropout=0.5,
                          complexity_block={"p_present": 0.5, "p_hypothesize": 0.0},
                          predict_y_block={"p_present": 1.0, "p_conditional": 0.5, "min_n_support": 1}) as ds:
        for batch in ds.iterate(steps=1, batch_size=32):
            batch = ds.collate(batch, device=torch.device("cpu"))
            batch["labels"] = batch["input_ids"].clone()[..., 1:]
            torch.manual_seed(0)
            logits = torch.randn(batch["input_ids"].shape[0], batch["input_ids"].shape[1], len(tokenizer))
            parts = _ce_split_metrics(batch, logits, ignore_index=tokenizer["<pad>"])
            assert "expression/anchor" in parts
            # the definition, recomputed independently: complexity absent AND predict_y
            # absent-or-conditional (a conditional block follows the expression and
            # cannot reach its logits under causal masking)
            qualifies = [
                batch["complexity_variant"][i] is None
                and (batch["predict_y"][i] is None or bool(batch["predict_y"][i]["conditional"]))
                for i in range(len(batch["complexity_variant"]))
            ]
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


def test_a_prompted_complexity_is_never_spelled_in_bytes(tokenizer) -> None:  # type: ignore[no-untyped-def]
    """Owner ruling 2026-08-27: bytes are for what the model PREDICTS. A complexity the
    caller states is compact, always -- the prompted-nibbles variant is gone, so the model
    never sees a byte span it was not asked to author."""
    for batch in _iterate(tokenizer, complexity_block={"p_present": 1.0, "p_hypothesize": 0.0}):
        for row, tokens in _rows(batch, tokenizer):
            assert batch["complexity_variant"][row] == "float"
            assert tokens[1:4] == ["<complexity>", "<float>", "</complexity>"]
            assert "<hypothesize>" not in tokens


def test_the_boundary_splits_compact_from_bytes_except_in_query_blocks(tokenizer) -> None:  # type: ignore[no-untyped-def]
    """Owner ruling 2026-08-27. Before <hypothesize> everything is GIVEN, so a number there
    is compact; after it everything is the model's, so a number there is bytes.

    <predict_y> is exempt: it is a query/answer block, not a property, so its force-fed x
    coordinates stay compact wherever the block sits. Without the exemption the rule would
    spell 18 dimensions of caller-supplied coordinates in 10 tokens each."""
    seen_boundary = seen_query_float = 0
    for batch in _iterate(tokenizer, complexity_block=HYPOTHESIS_ONLY,
                          predict_y_block=PREDICT_B):
        for row, tokens in _rows(batch, tokenizer):
            if "<hypothesize>" not in tokens:
                continue
            seen_boundary += 1
            boundary = tokens.index("<hypothesize>")

            in_query = False
            for position, token in enumerate(tokens):
                if token == "<predict_y>":
                    in_query = True
                elif token == "</predict_y>":
                    in_query = False
                if token == "<float>":
                    # Compact: either given (before the boundary) or a query argument.
                    assert position < boundary or in_query, \
                        f"a compact <float> after the boundary, outside a query block: {tokens}"
                    if in_query:
                        seen_query_float += 1
                if token == "<ieee754>":
                    # Bytes: only ever what the model authors, so only after the boundary.
                    assert position > boundary, \
                        f"an ieee754 span BEFORE the boundary: {tokens}"

    assert seen_boundary > 0, "vacuous: no instance carried the boundary"
    assert seen_query_float > 0, "vacuous: the exemption was never exercised"


# ---------------------------------------------------------------------------
# <predict_residual> -- the same shape as predict_y, four rules it must not share
# ---------------------------------------------------------------------------

# p_clean 0 so every instance has a real displacement to report; p_instance 0 so the
# outlier shove never fires and the target stays the ordinary noise draw. The rate range
# is validated whether or not outliers are enabled, so it carries a legal band.
NOISE_SPEC = {"p_clean": 0.0, "types": {"additive": 1.0}, "level": [0.05, 0.2],
              "outliers": {"p_instance": 0.0, "rate": [0.01, 0.1], "magnitude": [3.0, 3.0]}}
RESIDUAL_ALWAYS = {"p_present": 1.0, "p_conditional": 0.5, "min_n_support": 1}


def _noisy_source():  # type: ignore[no-untyped-def]
    """The default source draws clean targets, so the residual would be identically 0."""
    from symbolic_data import ProblemSource
    source = _source()
    return ProblemSource({"catalog": source.catalog,
                          "sampling": {"n_support": "prior", "n_validation": 0, "noise": NOISE_SPEC}})


def _iterate_noisy(tokenizer, steps=2, batch_size=16, **blocks):  # type: ignore[no-untyped-def]
    with FlashANSRDataset(source=_noisy_source(), tokenizer=tokenizer, padding="zero",
                          target_dialect="tagged", **blocks) as dataset:
        for batch in dataset.iterate(steps=steps, batch_size=batch_size):
            yield dataset.collate(batch, device=torch.device("cpu"))


def test_residual_block_shape_and_target(tokenizer) -> None:  # type: ignore[no-untyped-def]
    """Coordinates are caller-supplied and therefore compact; the displacement is the
    model's and therefore an ieee754 span, decoding EXACTLY to observed minus clean."""
    seen = 0
    for batch in _iterate_noisy(tokenizer, residual_block=RESIDUAL_ALWAYS):
        for row, tokens in _rows(batch, tokenizer):
            draw = batch["predict_residual"][row]
            if draw is None:
                continue
            seen += 1
            start = tokens.index("<predict_residual>")
            n_dims = len(draw["x"])
            assert tokens[start + 1] == "<point>"
            assert tokens[start + 2:start + 2 + n_dims] == ["<float>"] * n_dims
            for k in range(n_dims):
                assert float(batch["input_num"][row, start + 2 + k, 0]) == pytest.approx(
                    float(draw["x"][k]), rel=0, abs=0)
            assert tokens[start + 2 + n_dims:start + 4 + n_dims] == ["</point>", "<ieee754>"]
            span = tokens[start + 4 + n_dims:start + 4 + n_dims + IEEE754_N_BYTES]
            assert byte_tokens_to_float64(span) == draw["residual"]
            assert tokens[start + 4 + n_dims + IEEE754_N_BYTES:start + 6 + n_dims + IEEE754_N_BYTES] \
                == ["</ieee754>", "</predict_residual>"]
            # Loss discipline: opener, point and closer force-fed; the bytes are the model's.
            mask = batch["task_mask"][row].tolist()
            assert all(mask[start:start + 4 + n_dims]), "opener and the query are force-fed"
            assert not any(mask[start + 4 + n_dims:start + 4 + n_dims + IEEE754_N_BYTES])
    assert seen > 0, "vacuous: no instance carried the block"


def test_the_residual_point_is_not_held_out(tokenizer) -> None:  # type: ignore[no-untyped-def]
    """The opposite of predict_y. The target is observed-minus-clean AT that point, and the
    observation reaches the model only through the encoder -- delete the row and the target
    becomes an unobserved noise draw whose irreducible loss is the noise entropy."""
    checked = 0
    for batch in _iterate_noisy(tokenizer, residual_block=RESIDUAL_ALWAYS):
        for row, _ in _rows(batch, tokenizer):
            draw = batch["predict_residual"][row]
            if draw is None:
                continue
            n = int(batch["data_attn_mask"][row].sum())
            n_dims = len(draw["x"])
            x_rows = batch["x_tensors"][row, :n, :n_dims].numpy()
            x_star = np.asarray(draw["x"], dtype=NUMERIC_DTYPE_NP)
            assert np.any(np.all(x_rows == x_star, axis=1)), \
                "the queried point MUST still be in the encoder's support set"
            checked += 1
    assert checked > 0, "vacuous"


def test_the_residual_block_is_dropped_on_an_unconditioned_instance(tokenizer) -> None:  # type: ignore[no-untyped-def]
    """predict_y survives a nulled memory by pinning to the suffix, where the expression
    makes it function evaluation. The residual has no such fallback: with nulled memory the
    observation is unreachable in BOTH placements, so the block is dropped."""
    n_uncond = n_uncond_with_block = 0
    for batch in _iterate_noisy(tokenizer, steps=3, batch_size=32,
                                condition_dropout=0.5, residual_block=RESIDUAL_ALWAYS):
        for row, tokens in _rows(batch, tokenizer):
            if bool(batch["condition_mask"][row]):
                continue
            n_uncond += 1
            if batch["predict_residual"][row] is not None or "<predict_residual>" in tokens:
                n_uncond_with_block += 1
    assert n_uncond > 0, "vacuous: no unconditioned instance was drawn"
    assert n_uncond_with_block == 0, \
        f"{n_uncond_with_block} of {n_uncond} unconditioned instances carried the block"


def test_the_residual_block_requires_a_noise_mixture(tokenizer) -> None:  # type: ignore[no-untyped-def]
    """Without one the observed targets ARE the clean ones and every target is exactly 0.0,
    so the block would teach nothing but "emit eight zero bytes"."""
    with pytest.raises(ValueError, match="noise mixture"):
        FlashANSRDataset(source=_source(), tokenizer=tokenizer, padding="zero",
                         target_dialect="tagged", residual_block=RESIDUAL_ALWAYS)


def test_predict_y_and_the_residual_never_query_the_same_point(tokenizer) -> None:  # type: ignore[no-untyped-def]
    """predict_y deletes its row before the residual draws, so the two cannot collide."""
    both = 0
    for batch in _iterate_noisy(tokenizer, steps=3, batch_size=32,
                                predict_y_block={"p_present": 1.0, "p_conditional": 0.5, "min_n_support": 2},
                                residual_block=RESIDUAL_ALWAYS):
        for row, _ in _rows(batch, tokenizer):
            y_draw, r_draw = batch["predict_y"][row], batch["predict_residual"][row]
            if y_draw is None or r_draw is None:
                continue
            both += 1
            assert list(y_draw["x"]) != list(r_draw["x"]), \
                "predict_y's held-out point was handed to the residual block as well"
    assert both > 0, "vacuous: no instance carried both blocks"


# A mean and a spread for the stated complexity (owner rulings 2026-11-13): sigma log-normal in mu units.
COMPLEXITY_SPREAD = {"p_present": 1.0, "p_hypothesize": 0.0, "spread": {"median": 20000.0, "log_sd": 1.0}}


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
                         complexity_block={"p_present": 1.0, "p_hypothesize": 0.0, "spread": spread})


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
COMPLEXITY_FORMS = {"p_present": 1.0, "p_hypothesize": 0.0, "forms": {"exact": 1, "spread": 1, "bounds": 1},
                    "spread": {"median": 20000.0, "log_sd": 1.0}, "bounds": {"median": 20000.0, "log_sd": 1.0}}


@pytest.fixture(scope="module")
def range_tokenizer() -> Tokenizer:
    config = load_config(get_path("configs", "v24-template", "tokenizer.yaml"))
    config["special_tokens"] = list(config["special_tokens"]) + ["<range>"]
    return Tokenizer.from_config(config)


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
