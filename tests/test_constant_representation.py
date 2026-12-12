"""The constants representation of training targets, and the `<float>` loss mask.

Targets are the engine's tagged canonical form with every literal written by role (the integer-fraction format,
:mod:`flash_ansr.utils.numerals`): a fittable literal is ``<constant>``, a structural number an integer token or
``<frac> <p> <q>``. The compact ``<float>`` token carries a number the CALLER supplies (a stated complexity) on the
numeric channel; the model is never trained to emit it.

The streaming tests build a 'base'-engine catalog inline and pin placeholder-form skeletons.
"""
from typing import Any

import pytest
import torch

from flash_ansr import FlashANSRDataset, get_path
from flash_ansr.data.collate import BatchFormatter
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.utils import numerals
from flash_ansr.utils.config_io import load_config


COMPACT_TOKEN = "<float>"


@pytest.fixture(scope="module")
def tokenizer() -> Tokenizer:
    return Tokenizer.from_config(get_path("configs", "test", "tokenizer.yaml"))


def _placeholder_catalog():
    """A 'base'-engine catalog pinned to placeholder-form skeletons."""
    from symbolic_data.generative import LampleChartonCatalog

    catalog_cfg = {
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
            "n_support_prior": {"name": "uniform", "kwargs": {"low": 4, "high": 16, "min_value": 4, "max_value": 16}},
        },
        "variables": ["x1", "x2", "x3"],
        "operator_weights": {"+": 10, "-": 10, "*": 10, "sin": 2},
    }
    catalog = LampleChartonCatalog.from_config(catalog_cfg)
    catalog.skeletons = {
        ("*", "<constant>", "x1"),
        ("+", "<constant>", "*", "<constant>", "x2"),
        ("+", "*", "<constant>", "x1", "*", "<constant>", "sin", "x2"),
        ("+", "<constant>", "+", "*", "<constant>", "x1", "*", "<constant>", "x3"),
    }
    catalog.skeleton_codes = catalog.compile_codes()
    return catalog


def _placeholder_source():
    from symbolic_data import ProblemSource

    return ProblemSource({
        "catalog": _placeholder_catalog(),
        "sampling": {"n_support": "prior", "n_validation": 0, "noise": 0.0},
    })


# ---------------------------------------------------------------------------
# The vocabulary: the tagged dialect, verified against a live engine
# ---------------------------------------------------------------------------

#: Prefix expressions whose canonical simplify output exercises every delimiter the
#: tagged dialect emits (n-ary bags plus the subtract/divide role markers).
_TAGGED_PROBES = [
    ["+", "x1", "*", "2", "x2"],
    ["-", "x1", "x2"],
    ["/", "x1", "x2"],
    ["+", "*", "3", "x1", "/", "x2", "-", "x3", "1"],
    ["sin", "+", "x1", "1"],
    ["pow", "x1", "1.5"],
]


@pytest.fixture(scope="module")
def engine():  # type: ignore[no-untyped-def]
    from simplipy import SimpliPyEngine

    return SimpliPyEngine.load("base", install=True)


def _live_tagged_outputs(engine) -> list[list[str]]:  # type: ignore[no-untyped-def]
    # The tagged canonical is simplify run IN the tagged dialect (contract A3).
    return [list(engine.simplify(engine.to_tagged(list(probe)))) for probe in _TAGGED_PROBES]


def test_the_vocabulary_carries_the_live_tagged_dialect(engine, tokenizer: Tokenizer) -> None:  # type: ignore[no-untyped-def]
    tags = {token for output in _live_tagged_outputs(engine) for token in output if token.startswith("<")}
    # Sanity on the probe set itself: the engine really does emit the n-ary delimiters.
    assert {"<add>", "</add>", "<mul>", "</mul>", "<sub>", "<div>"} <= tags
    missing = sorted(tag for tag in tags if tag not in tokenizer)
    assert not missing, f"tagged-dialect tokens missing from the vocabulary: {missing}"


def test_a_tagged_target_encodes_end_to_end(engine, tokenizer: Tokenizer) -> None:  # type: ignore[no-untyped-def]
    """A canonical tagged expression, every literal spelled in the format or written <constant>, encodes and
    decodes back unchanged, with no <unk>."""
    from flash_ansr.utils.skeleton import numeral_value

    unk_id = tokenizer["<unk>"]
    saw_number = False
    for output in _live_tagged_outputs(engine):
        serialized: list[str] = []
        for token in output:
            if numeral_value(token) is not None:
                spelled = numerals.spell_numeral(token)
                serialized.extend(spelled if spelled is not None else ["<constant>"])
                saw_number = True
            else:
                serialized.append(token)
        ids = tokenizer.encode(serialized, oov="unk")
        assert unk_id not in ids, f"unencodable tagged target {serialized}"
        assert tokenizer.decode(ids, special_tokens=True) == serialized
    assert saw_number, "the probes must exercise at least one literal"


def test_the_format_tokens_are_disjoint_from_expression_tokens() -> None:
    config = load_config(get_path("configs", "test", "tokenizer.yaml"))
    expression_tokens = set(config["operators"]) | set(config["variables"])
    assert not (set(numerals.NUMERAL_SPECIAL_TOKENS) | {COMPACT_TOKEN, "<constant>"}) & expression_tokens


# ---------------------------------------------------------------------------
# The format gate, and collation under it
# ---------------------------------------------------------------------------


def test_the_format_tokens_are_required() -> None:
    tokenizer = Tokenizer(
        vocab=["x1", "x2", "x3"],
        special_tokens=["<pad>", "<bos>", "<eos>", "<constant>", "<expression>", "</expression>"],
    )

    class _DummyCatalog:
        simplipy_engine = None
        variables = ["x1", "x2", "x3"]

    class _DummySource:
        config = {"catalog": {"type": "lample_charton"}, "sampling": {"n_support": "prior", "n_validation": 0}}
        max_n_support = 4
        catalog = _DummyCatalog()

    with pytest.raises(ValueError, match="uint_frac_masked"):
        FlashANSRDataset(source=_DummySource(), tokenizer=tokenizer, padding="zero", target_dialect="tagged")


def test_collate_labels_are_unmasked_shifted_inputs(tokenizer: Tokenizer) -> None:
    """Collation itself: labels = input_ids[..., 1:], no masking."""
    formatter = BatchFormatter(tokenizer=tokenizer)
    batch = {
        "input_ids": [
            [tokenizer["<bos>"], tokenizer["x1"], tokenizer["<constant>"], tokenizer["<eos>"]],
            [tokenizer["<bos>"], tokenizer["x2"], tokenizer["<eos>"]],
        ],
        "x_tensors": [torch.zeros((2, 2)), torch.zeros((2, 2))],
        "y_tensors": [torch.zeros((2, 1)), torch.zeros((2, 1))],
        "constants": [[0.5], []],
    }
    collated = formatter.collate(batch, device="cpu")
    assert collated["labels"].tolist() == collated["input_ids"][:, 1:].tolist()


def test_dataset_with_preprocessor_prompting_is_guarded(tokenizer: Tokenizer) -> None:
    """The prompt serializer rebuilds the expression body from the raw skeleton and would
    silently discard the target serialization: iterate(preprocess=True) must refuse."""
    from flash_ansr.preprocessing import FlashANSRPreprocessor

    source = _placeholder_source()
    preprocessor = FlashANSRPreprocessor(
        simplipy_engine=source.catalog.simplipy_engine,
        tokenizer=tokenizer,
        catalog=source.catalog,
        prompt_config=load_config(get_path("configs", "test", "dataset_train.yaml"))["preprocessor"]["prompt"],
    )
    with FlashANSRDataset(source=source, tokenizer=tokenizer, padding="zero", target_dialect="tagged",
                          preprocessor=preprocessor) as dataset:
        with pytest.raises(NotImplementedError):
            next(iter(dataset.iterate(steps=1, batch_size=2, preprocess=True)))


# ---------------------------------------------------------------------------
# Loss mask: CE terms whose TARGET token is <float> are exactly zero
# ---------------------------------------------------------------------------

def _tiny_model(tokenizer: Tokenizer):
    from simplipy import SimpliPyEngine
    from flash_ansr.model.flash_ansr_model import FlashANSRModel

    cfg = load_config(get_path("configs", "test", "model.yaml"))
    kwargs = {k: v for k, v in cfg.items() if k not in ("simplipy_engine", "tokenizer")}
    engine = SimpliPyEngine.load("base", install=True)
    model = FlashANSRModel(simplipy_engine=engine, tokenizer=tokenizer, **kwargs)
    model.eval()
    return model


#: The spelled tokens of the expression in row 0: the model must learn to emit these.
_SPELLED = ("<constant>", "<frac>", "<3>", "<2>")


def _float_mask_batch(tokenizer: Tokenizer) -> dict[str, Any]:
    """Two sequences; row 0 carries a prompt-span <float> and a <float> inside the expression, plus a
    <constant> and a spelled fraction."""
    tokens_row0 = [
        "<bos>",
        "<prompt>", "<complexity>", "<float>", "</complexity>", "</prompt>",
        "<expression>", "<mul>", "<float>", "<constant>", "pow", "x1", "<frac>", "<3>", "<2>", "</mul>",
        "</expression>",
        "<eos>",
    ]
    prompt_mask_row0 = [False] + [True] * 5 + [False] * (len(tokens_row0) - 6)
    numeric_row0 = [float("nan")] * len(tokens_row0)
    numeric_row0[3] = 5.0    # prompt complexity value
    numeric_row0[8] = 2.5    # a caller-supplied value inside the expression

    tokens_row1 = ["<bos>", "<expression>", "sin", "x1", "</expression>", "<eos>"]
    prompt_mask_row1 = [False] * len(tokens_row1)
    numeric_row1 = [float("nan")] * len(tokens_row1)

    return {
        "input_ids": [tokenizer.encode(tokens_row0), tokenizer.encode(tokens_row1)],
        "input_num": [numeric_row0, numeric_row1],
        "prompt_mask": [prompt_mask_row0, prompt_mask_row1],
        "x_tensors": [torch.randn(6, 10), torch.randn(6, 10)],
        "y_tensors": [torch.randn(6, 1), torch.randn(6, 1)],
        "constants": [[2.5], []],
    }


def _pipeline_masks(trainer, batch: dict[str, Any]) -> None:  # type: ignore[no-untyped-def]
    trainer._apply_prompt_mask(batch)
    trainer._apply_float_target_mask(batch)


def test_float_target_loss_is_exactly_zero(tokenizer: Tokenizer) -> None:
    from flash_ansr.train import Trainer

    model = _tiny_model(tokenizer)
    pad_id = tokenizer["<pad>"]
    float_id = tokenizer[COMPACT_TOKEN]

    trainer = object.__new__(Trainer)
    trainer.model = model
    trainer.device = torch.device("cpu")
    trainer.metrics_ignore_index = pad_id
    trainer.cross_entropy_loss = torch.nn.CrossEntropyLoss(ignore_index=pad_id)

    formatter = BatchFormatter(tokenizer=tokenizer)
    batch = formatter.collate(_float_mask_batch(tokenizer), device="cpu")
    input_ids = batch["input_ids"]

    with torch.no_grad():
        data = torch.cat([batch["x_tensors"], batch["y_tensors"]], dim=-1)
        logits = model(input_ids, data, input_num=batch.get("input_num"),
                       data_attn_mask=batch["data_attn_mask"])

    target_is_float = input_ids[..., 1:] == float_id
    # Row 0 has one prompt-span <float> target and one expression <float> target.
    assert int(target_is_float[0].sum()) == 2

    def pipeline_loss(labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        work = dict(batch)
        work["labels"] = labels.clone()
        _pipeline_masks(trainer, work)
        flat_logits = logits[:, :-1].reshape(-1, logits.shape[-1])
        flat_labels = work["labels"].reshape(-1)
        total = trainer.cross_entropy_loss(flat_logits, flat_labels)
        per_position = torch.nn.functional.cross_entropy(
            flat_logits, flat_labels, ignore_index=pad_id, reduction="none"
        ).reshape(labels.shape)
        return total, per_position

    labels = batch["labels"]
    total, per_position = pipeline_loss(labels)

    # The CE terms whose TARGET token is <float> are exactly zero: prompt span AND expression alike.
    assert torch.all(per_position[target_is_float] == 0.0)

    # Loss at the spelled positions is NONZERO (the model must learn to emit them).
    spelled_ids = torch.tensor([tokenizer[t] for t in _SPELLED])
    target_is_spelled = torch.isin(input_ids[..., 1:], spelled_ids)
    assert target_is_spelled.any()
    assert torch.all(per_position[target_is_spelled] > 0.0)

    # Perturbing the label at <float>-target positions leaves the total loss unchanged.
    perturbed = labels.clone()
    perturbed[target_is_float] = tokenizer["x2"]
    total_perturbed, _ = pipeline_loss(perturbed)
    assert torch.equal(total, total_perturbed)

    # Perturbing a spelled-target label must CHANGE the loss (guards against over-masking).
    perturbed_spelled = labels.clone()
    perturbed_spelled[target_is_spelled] = tokenizer["x2"]
    total_spelled, _ = pipeline_loss(perturbed_spelled)
    assert not torch.equal(total, total_spelled)


def test_the_mask_is_keyed_on_shifted_targets_not_inputs(tokenizer: Tokenizer) -> None:
    """Guards the off-by-one: the term AT the <float> position (whose target is the
    NEXT token) must stay unmasked; the term whose TARGET is <float> is masked."""
    from flash_ansr.data.collate import mask_float_targets

    pad_id = tokenizer["<pad>"]
    float_id = tokenizer[COMPACT_TOKEN]
    row = ["<bos>", "<expression>", "<mul>", "<float>", "x2", "</mul>", "</expression>", "<eos>"]
    input_ids = torch.tensor([tokenizer.encode(row)])
    labels = input_ids[..., 1:].clone()

    masked = mask_float_targets(labels, input_ids, float_id, pad_id)

    q = row.index("<float>")
    # labels[p] is the target of position p (= input token p+1).
    assert masked[0, q - 1] == pad_id                    # target IS <float> -> masked
    assert masked[0, q] == tokenizer["x2"]               # context is <float>, target 'x2': NOT masked
    for p, token in enumerate(row[1:]):
        if token != "<float>":
            assert masked[0, p] == tokenizer[token]


def test_the_trainer_applies_the_float_mask_in_both_train_and_val() -> None:
    """The seam must be wired into both _train_step and _validate_step."""
    import inspect
    from flash_ansr.train import Trainer

    train_src = inspect.getsource(Trainer._train_step)
    val_src = inspect.getsource(Trainer._validate_step)
    assert "_apply_float_target_mask" in train_src
    assert "_apply_float_target_mask" in val_src


# ---------------------------------------------------------------------------
# Constant counting: one per constant, whatever its spelling
# ---------------------------------------------------------------------------

def test_scoring_counts_each_constant_as_one() -> None:
    from flash_ansr.scoring import count_constants, is_constant_token

    assert is_constant_token("<float>") is True
    assert is_constant_token("<constant>") is True
    # A realized fraction is one token, so one constant.
    assert count_constants(["*", "<constant>", "pow", "x1", "3/2"]) == 2
    assert count_constants(["+", "*", "<float>", "x1", "<constant>"]) == 2
    assert count_constants(None) == 0
