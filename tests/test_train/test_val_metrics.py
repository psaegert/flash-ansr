"""The validation losses are means over the validation set's supervised tokens: neither the batch size nor the
padding length moves them. (A mean of per-batch means weighted by each batch's padded length moved with both.)"""
import contextlib
from typing import Any
from unittest import mock

import pytest
import torch

from flash_ansr.train.train import Trainer, margin_cross_entropy

IGNORE = -100
VOCAB = 7
LENGTHS = (2, 9, 4, 3, 11, 5, 2, 7, 6)  # nine sequences: batches of 3 and of 8 carry different token counts
Z_LOSS_WEIGHT = 0.01


class _Model(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.embed = torch.nn.Embedding(VOCAB, 5)
        self.output = torch.nn.Linear(5, VOCAB)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=generator))

    def forward(self, input_ids: torch.Tensor, data_tensor: Any, input_num: Any = None,  # noqa: ANN401
                data_attn_mask: Any = None, condition_mask: Any = None) -> torch.Tensor:  # noqa: ANN401
        return self.output(self.embed(input_ids.long()))


def _examples() -> list[list[int]]:
    generator = torch.Generator().manual_seed(1)
    return [torch.randint(1, VOCAB, (n,), generator=generator).tolist() for n in LENGTHS]


class _ValData:
    """Yields the nine sequences in batches; ``collate`` pads every batch to ``pad_to`` tokens."""

    def __init__(self, pad_to: int) -> None:
        self.examples = _examples()
        self.pad_to = pad_to

    def iterate(self, size: int, batch_size: int, **_: Any):  # noqa: ANN201, ANN401
        for start in range(0, size, batch_size):
            yield self.examples[start:start + batch_size]

    def collate(self, rows: list[list[int]], device: torch.device) -> dict[str, torch.Tensor]:
        ids = torch.zeros((len(rows), self.pad_to), dtype=torch.long)
        labels = torch.full((len(rows), self.pad_to - 1), IGNORE, dtype=torch.long)
        for i, row in enumerate(rows):
            ids[i, :len(row)] = torch.tensor(row)
            labels[i, :len(row) - 1] = torch.tensor(row[1:])
        return {"input_ids": ids, "labels": labels, "x_tensors": torch.zeros((len(rows), 1, 1)),
                "y_tensors": torch.zeros((len(rows), 1, 1)), "data_attn_mask": torch.ones((len(rows), 1), dtype=torch.bool)}


def _validate(pad_to: int, batch_size: int) -> dict[str, float]:
    trainer = object.__new__(Trainer)
    trainer.model = _Model()
    trainer.val_dataset = _ValData(pad_to)  # type: ignore[assignment]
    trainer.device = torch.device("cpu")
    trainer.amp_dtype = torch.float32
    trainer.metrics_ignore_index = IGNORE
    trainer.outlier_loss_weight = 0.0
    trainer.z_loss_weight = Z_LOSS_WEIGHT
    trainer.decoder_max_seq_len = 32
    trainer._effective_validate_num_workers = lambda: 1  # type: ignore[method-assign]
    for name in ("_apply_prompt_mask", "_apply_task_mask", "_apply_float_target_mask"):
        setattr(trainer, name, lambda batch: None)
    logged: dict[str, float] = {}

    def log(step: int, val_ce_loss: float, extra: "dict[str, float] | None" = None) -> None:
        logged.update(extra or {})
        logged["val_ce_loss"] = val_ce_loss

    trainer._log_validation_metrics = log  # type: ignore[method-assign]
    with mock.patch("torch.autocast", lambda *args, **kwargs: contextlib.nullcontext()):
        trainer._validate_step(1, len(LENGTHS), batch_size, False)
    return logged


def _expected() -> tuple[float, float]:
    """The cross-entropy (margin form) and the z-loss summed over every supervised token, each divided by their
    number, one sequence at a time without padding."""
    model = _Model()
    ce, z, n = 0.0, 0.0, 0
    with torch.no_grad():
        for row in _examples():
            logits = model(torch.tensor([row]), None)[0, :-1]
            ce += float(margin_cross_entropy(logits, torch.tensor(row[1:]), IGNORE).sum())
            z += float(torch.logsumexp(logits, dim=-1).square().sum())
            n += len(row) - 1
    return ce / n, z / n


@pytest.mark.parametrize("pad_to", [12, 20])
@pytest.mark.parametrize("batch_size", [3, 8])
def test_the_losses_are_means_over_the_supervised_tokens(pad_to: int, batch_size: int) -> None:
    ce, z = _expected()
    logged = _validate(pad_to, batch_size)
    assert logged["val_ce_loss"] == pytest.approx(ce, rel=1e-6)
    assert logged["val_z_loss"] == pytest.approx(z, rel=1e-6)
    assert logged["val_loss"] == pytest.approx(ce + Z_LOSS_WEIGHT * z, rel=1e-6)
