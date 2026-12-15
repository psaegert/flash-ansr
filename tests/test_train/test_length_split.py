"""``length_split``: a batch whose targets pad past ``above_tokens`` is taken in ``micro_batches`` pieces and trains the
same objective as the batch in one piece, the token-weighted mean over the WHOLE batch (never a mean of the pieces'
means), whatever the pieces' target lengths. A batch at or below the length is one piece, untouched.

Same harness as test_accumulation: the T8.3 recipe's model with its widths shrunk, on the golden file's stored
training batch, float32 on the CPU, held in eval mode so that dropout draws nothing.
"""
from __future__ import annotations

from typing import Any, Iterator

import pytest
import torch
from test_accumulation import (  # noqa: F401  (fixtures)
    GRADIENT_RTOL, _relative, _supervised_per_micro_batch, kit, one_thread, ragged_batch, trainer)

from flash_ansr.train.train import _length_split


@pytest.fixture()
def split(trainer: Any) -> Iterator[Any]:  # noqa: F811
    """The trainer with ``length_split`` set by the test; restored afterwards."""
    before = (trainer.length_split, trainer.n_split_steps)
    try:
        yield trainer
    finally:
        trainer.length_split, trainer.n_split_steps = before
        trainer.optimizer.zero_grad(set_to_none=True)


def _gradient(run: Any, batch: dict[str, Any]) -> torch.Tensor:
    run.optimizer.zero_grad(set_to_none=True)
    run._train_step(dict(batch), 0, do_optimizer_step=False)
    gradient = torch.cat([p.grad.detach().flatten() for p in run.model.parameters() if p.grad is not None])
    run.optimizer.zero_grad(set_to_none=True)
    return gradient


def _logged(run: Any, batch: dict[str, Any]) -> dict[str, float]:
    logged: dict[str, float] = {}

    def capture(step: int, ce_loss: float, total_loss: float, total_gradient_norm: Any,
                extra: dict[str, float] | None = None) -> None:
        logged.update({"ce": float(ce_loss), "loss": float(total_loss), "grad_norm": float(total_gradient_norm)})
        for key in ("train_outlier_loss", "train_z_loss", "n_split_steps"):
            if extra and key in extra:
                logged[key] = float(extra[key])

    state = {name: tensor.detach().clone() for name, tensor in run.model.state_dict().items()}
    log_metrics, run._log_metrics = run._log_metrics, capture
    try:
        run._train_step(dict(batch), 0)
    finally:
        run._log_metrics = log_metrics
        run.model.load_state_dict(state)
        run.optimizer.zero_grad(set_to_none=True)
    return logged


def test_the_padded_length_is_the_one_collate_pads_to(trainer: Any, ragged_batch: dict[str, Any]) -> None:  # noqa: F811
    for rows in ([0, 1, 2, 3, 4, 5, 6, 7], [0], [3, 5], [7, 6, 1]):
        batch = {key: kit._rows(value, rows) for key, value in ragged_batch.items()}
        collated = trainer.train_dataset.collate(dict(batch), device="cpu")
        assert trainer.train_dataset.token_bucket_length(batch) == collated["input_ids"].shape[1], rows


def test_a_long_batch_in_two_unequal_halves_trains_the_whole_batch(split: Any, ragged_batch: dict[str, Any]) -> None:  # noqa: F811
    padded = split.train_dataset.token_bucket_length(ragged_batch)
    whole = _gradient(split, ragged_batch)
    split.length_split = (padded - 1, 2)
    counts = _supervised_per_micro_batch(split, ragged_batch, 2)
    # The case this test exists for: the halves carry different numbers of target tokens.
    assert max(counts) >= 1.2 * min(counts), counts
    assert split._micro_batch_count(dict(ragged_batch)) == 2
    halves = _gradient(split, ragged_batch)
    assert _relative(halves, whole) < GRADIENT_RTOL, (counts, _relative(halves, whole))


def test_a_mean_of_the_halves_means_would_fail_this_test(split: Any, ragged_batch: dict[str, Any]) -> None:  # noqa: F811
    """The control: weighting each half by its own token count moves the gradient far past the tolerance."""
    counts = _supervised_per_micro_batch(split, ragged_batch, 2)
    rows = len(ragged_batch["x_tensors"]) // 2
    halves = [{key: kit._rows(value, list(range(i * rows, (i + 1) * rows))) for key, value in ragged_batch.items()}
              for i in range(2)]
    per_half = [_gradient(split, half) for half in halves]
    mean_of_means = (per_half[0] + per_half[1]) / 2
    token_weighted = (per_half[0] * counts[0] + per_half[1] * counts[1]) / sum(counts)
    assert _relative(mean_of_means, token_weighted) > 100 * GRADIENT_RTOL


def test_the_logged_losses_are_the_whole_batch_means(split: Any, ragged_batch: dict[str, Any]) -> None:  # noqa: F811
    whole = _logged(split, ragged_batch)
    split.length_split = (split.train_dataset.token_bucket_length(ragged_batch) - 1, 2)
    halves = _logged(split, ragged_batch)
    for key, value in whole.items():
        assert halves[key] == pytest.approx(value, rel=1e-5, abs=1e-9), key
    assert halves["n_split_steps"] == 1


def test_a_batch_at_the_length_is_one_piece_and_untouched(split: Any, ragged_batch: dict[str, Any]) -> None:  # noqa: F811
    whole = _gradient(split, ragged_batch)
    split.length_split = (split.train_dataset.token_bucket_length(ragged_batch), 2)
    assert split._micro_batch_count(dict(ragged_batch)) == 1
    assert torch.equal(_gradient(split, ragged_batch), whole)
    assert split.n_split_steps == 0


def test_only_split_steps_are_counted(split: Any, ragged_batch: dict[str, Any]) -> None:  # noqa: F811
    padded = split.train_dataset.token_bucket_length(ragged_batch)
    split.length_split = (padded - 1, 2)
    split.n_split_steps = 0
    split._micro_batch_count(dict(ragged_batch))
    split._micro_batch_count(dict(ragged_batch))
    split.length_split = (padded, 2)
    split._micro_batch_count(dict(ragged_batch))
    assert split.n_split_steps == 2


@pytest.mark.parametrize("block", [
    {"above_tokens": 512},
    {"above_tokens": 512, "micro_batches": 2, "extra": 1},
    {"above_tokens": 0, "micro_batches": 2},
    {"above_tokens": 512, "micro_batches": 1},
    [512, 2],
])
def test_a_malformed_block_is_refused(block: Any) -> None:
    with pytest.raises(ValueError, match="length_split"):
        _length_split(block)


def test_the_block_reads() -> None:
    assert _length_split(None) is None
    assert _length_split({"above_tokens": 512, "micro_batches": 2}) == (512, 2)


def test_accumulation_and_a_length_split_are_refused_together() -> None:
    from flash_ansr.train.train import Trainer

    bare = object.__new__(Trainer)
    with pytest.raises(ValueError, match="gradient_accumulation_steps must be 1"):
        Trainer.__init__(bare, model=None, optimizer=None, amp_dtype=torch.float32, scaler=None,  # type: ignore[arg-type]
                         lr_scheduler=None, batch_size=8, train_dataset=None, val_dataset=None,  # type: ignore[arg-type]
                         gradient_accumulation_steps=2,
                         config={"length_split": {"above_tokens": 512, "micro_batches": 2}})
