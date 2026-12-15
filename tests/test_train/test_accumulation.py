"""Gradient accumulation must train the objective of the whole batch: one step over K micro-batches gives the gradient
and the logged losses of the same step taken in one piece, whatever the micro-batches' target lengths.

The model is the T8.3 recipe's with its widths shrunk (``tests/data/make_golden_t83.py``), on the golden file's stored
training batch: real rows from the training stream, whose targets differ in length. Float32 on the CPU, and the model
is held in eval mode so that dropout draws nothing (the step itself is unchanged).
"""
from __future__ import annotations

import importlib.util
import os
from typing import Any, Iterator

import pytest
import torch

from flash_ansr.train.train import _z_loss, margin_cross_entropy

_SPEC = importlib.util.spec_from_file_location(
    "make_golden_t83", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data",
                                    "make_golden_t83.py"))
assert _SPEC is not None and _SPEC.loader is not None
kit = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(kit)

#: Relative L2 distance allowed between the accumulated and the one-piece gradient. Float32 summation order alone
#: moves it by ~1e-7 (measured); a micro-batch weighted by its own token count instead of the batch's moves it by
#: 0.1 to 0.5 on these batches.
GRADIENT_RTOL = 1e-5


@pytest.fixture(autouse=True)
def one_thread() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def trainer(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Any]:
    config_dir = kit.stream_config_dir(str(tmp_path_factory.mktemp("accumulation")))
    built = kit.small_trainer(config_dir)
    try:
        built._setup_training_state("cpu", verbose=False)
        model = built.model
        model.train = lambda mode=True: torch.nn.Module.train(model, False)
        yield built
    finally:
        built._release_datasets()


@pytest.fixture(scope="module")
def ragged_batch() -> dict[str, Any]:
    stored = torch.load(kit.GOLDEN_PATH, weights_only=True)["train_batch"]
    return {key: value for key, value in stored.items() if key not in kit.DROPPED_BATCH_KEYS}


def _rows(batch: dict[str, Any], indices: list[int]) -> dict[str, Any]:
    return {key: kit._rows(value, indices) for key, value in batch.items()}


def _supervised_per_micro_batch(trainer: Any, batch: dict[str, Any], k: int) -> list[int]:
    """Target tokens of each micro-batch after the trainer's label masks, as ``_train_step`` splits the batch."""
    size = len(batch["x_tensors"]) // k
    counts = []
    for i in range(k):
        micro_batch = trainer.train_dataset.collate(_rows(batch, list(range(i * size, (i + 1) * size))),
                                                    device=trainer.device)
        trainer._apply_prompt_mask(micro_batch)
        trainer._apply_task_mask(micro_batch)
        trainer._apply_float_target_mask(micro_batch)
        counts.append(int(torch.ne(micro_batch["labels"], trainer.metrics_ignore_index).sum()))
    return counts


def _gradient(trainer: Any, batch: dict[str, Any], k: int) -> torch.Tensor:
    trainer.optimizer.zero_grad(set_to_none=True)
    trainer.gradient_accumulation_steps = k
    try:
        trainer._train_step(dict(batch), 0, do_optimizer_step=False)
        return torch.cat([parameter.grad.detach().flatten() for parameter in trainer.model.parameters()
                          if parameter.grad is not None])
    finally:
        trainer.gradient_accumulation_steps = 1
        trainer.optimizer.zero_grad(set_to_none=True)


def _logged(trainer: Any, batch: dict[str, Any], k: int) -> dict[str, float]:
    """What one full step logs, from unchanged parameters (restored after the optimizer moved them)."""
    logged: dict[str, float] = {}

    def capture(step: int, ce_loss: float, total_loss: float, total_gradient_norm: Any,
                extra: dict[str, float] | None = None) -> None:
        logged.update({"ce": float(ce_loss), "loss": float(total_loss), "grad_norm": float(total_gradient_norm)})
        for key in ("train_outlier_loss", "train_z_loss"):
            if extra and key in extra:
                logged[key] = float(extra[key])

    state = {name: tensor.detach().clone() for name, tensor in trainer.model.state_dict().items()}
    log_metrics = trainer._log_metrics
    trainer._log_metrics = capture
    trainer.gradient_accumulation_steps = k
    try:
        trainer._train_step(dict(batch), 0)
    finally:
        trainer._log_metrics = log_metrics
        trainer.gradient_accumulation_steps = 1
        trainer.model.load_state_dict(state)
        trainer.optimizer.zero_grad(set_to_none=True)
    return logged


def _relative(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm())


@pytest.mark.parametrize("k", [2, 4])
def test_ragged_micro_batches_give_the_whole_batch_gradient(trainer: Any, ragged_batch: dict[str, Any], k: int) -> None:
    counts = _supervised_per_micro_batch(trainer, ragged_batch, k)
    # The case this test exists for: micro-batches whose target lengths differ (else it cannot fail).
    assert max(counts) >= 1.2 * min(counts), counts
    whole = _gradient(trainer, ragged_batch, 1)
    accumulated = _gradient(trainer, ragged_batch, k)
    assert _relative(accumulated, whole) < GRADIENT_RTOL, (counts, _relative(accumulated, whole))


def test_equal_micro_batches_give_the_whole_batch_gradient(trainer: Any, ragged_batch: dict[str, Any]) -> None:
    """The control: every micro-batch holds the same rows, so equal counts."""
    batch = _rows(ragged_batch, [0, 1] * 4)
    counts = _supervised_per_micro_batch(trainer, batch, 4)
    assert len(set(counts)) == 1, counts
    assert _relative(_gradient(trainer, batch, 4), _gradient(trainer, batch, 1)) < GRADIENT_RTOL


@pytest.mark.parametrize("k", [2, 4])
def test_logged_losses_are_the_whole_batch_means(trainer: Any, ragged_batch: dict[str, Any], k: int) -> None:
    whole = _logged(trainer, ragged_batch, 1)
    accumulated = _logged(trainer, ragged_batch, k)
    assert set(accumulated) == set(whole)
    assert {"ce", "loss", "grad_norm", "train_outlier_loss", "train_z_loss"} <= set(whole)
    for key, value in whole.items():
        assert accumulated[key] == pytest.approx(value, rel=1e-5, abs=1e-9), key


def test_one_piece_step_logs_its_own_means_exactly(trainer: Any, ragged_batch: dict[str, Any]) -> None:
    """Without accumulation the logged losses are the batch's means, bit for bit, as computed here from one forward."""
    logged = _logged(trainer, ragged_batch, 1)
    micro_batch = trainer.train_dataset.collate(dict(ragged_batch), device=trainer.device)
    trainer._apply_prompt_mask(micro_batch)
    trainer._apply_task_mask(micro_batch)
    trainer._apply_float_target_mask(micro_batch)
    data = kit_assemble(trainer, micro_batch)
    with torch.no_grad():
        logits = trainer.model(micro_batch["input_ids"], data, input_num=micro_batch.get("input_num", None),
                               data_attn_mask=micro_batch["data_attn_mask"].to(trainer.device),
                               condition_mask=micro_batch.get("condition_mask", None))
        flat_logits = logits[:, :-1].reshape(-1, logits.shape[-1])
        flat_labels = micro_batch["labels"].reshape(-1)
        valid = torch.ne(flat_labels, trainer.metrics_ignore_index)
        ce = margin_cross_entropy(flat_logits, flat_labels, trainer.metrics_ignore_index).sum() / valid.sum().clamp_min(1)
        z = _z_loss(flat_logits, valid)
        outlier = trainer._outlier_loss(trainer._outlier_scores(micro_batch))
        loss = (ce + trainer.outlier_loss_weight * outlier + trainer.z_loss_weight * z) / 1 + 0.0
    assert logged["ce"] == float(ce)
    assert logged["train_z_loss"] == float(z)
    assert logged["train_outlier_loss"] == float(outlier)
    assert logged["loss"] == float(loss)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_compiled_accumulation_with_cuda_graphs(tmp_path: Any, ragged_batch: dict[str, Any]) -> None:
    """``torch.compile(mode="reduce-overhead")`` replays CUDA graphs. With K > 1 a gradient that a backward hands over
    as ``.grad`` must not stay in the graph's pool, or the next micro-batch's replay overwrites it (torch raises).
    Several steps, so that the graphs are replayed, not only recorded. The tolerance allows the GPU's TF32 matmuls; a
    micro-batch weighted by its own token count would be off by ~0.15 here."""
    trainer = kit.small_trainer(kit.stream_config_dir(str(tmp_path)))
    try:
        trainer._setup_training_state("cuda", verbose=False)
        model = trainer.model
        model.train = lambda mode=True: torch.nn.Module.train(model, False)
        trainer.model = torch.compile(model, mode="reduce-overhead")
        distances = []
        for _ in range(3):
            whole = _gradient(trainer, ragged_batch, 1)
            for k in (2, 4):
                distances.append(_relative(_gradient(trainer, ragged_batch, k), whole))
        assert max(distances) < 1e-2, distances
    finally:
        trainer._release_datasets()


def kit_assemble(trainer: Any, micro_batch: dict[str, Any]) -> torch.Tensor:
    from flash_ansr.data.error_bars import assemble_data
    return assemble_data(micro_batch["x_tensors"], micro_batch["y_tensors"], micro_batch.get("err_tensors"),
                         error_bars=bool(getattr(trainer.model, "encoder_error_bars", False)))
