import os
import tempfile
from unittest import mock
import copy
import random

import torch

from flash_ansr.utils.weights import save_weights

from flash_ansr.train import Trainer
from flash_ansr import get_path


class _TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)

    def forward(self, x):  # pragma: no cover - not used
        return self.linear(x)


def _build_resume_trainer(with_scheduler: bool = True, scaler_enabled: bool = True) -> Trainer:
    trainer = object.__new__(Trainer)
    trainer.model = _TinyModel()
    trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.1)
    trainer.amp_dtype = torch.float16 if scaler_enabled else torch.bfloat16
    trainer.scaler = torch.amp.GradScaler(enabled=scaler_enabled)
    trainer.lr_scheduler = (
        torch.optim.lr_scheduler.LambdaLR(trainer.optimizer, lr_lambda=lambda step: 1.0) if with_scheduler else None
    )
    trainer.batch_size = 1
    trainer.train_dataset = None  # type: ignore[assignment]
    trainer.val_dataset = None  # type: ignore[assignment]
    trainer.gradient_accumulation_steps = 1
    trainer.config = {}
    trainer.device = torch.device("cpu")
    trainer.metrics_ignore_index = -100
    trainer.total_pflops = 0.0
    trainer.encoder_parameters = 1
    trainer.decoder_parameters = 1
    trainer._prompt_token_ids = {"complexity": None}
    trainer.prompt_combo_counts = {}
    trainer.prompt_total_samples = 0
    return trainer


def test_load_checkpoint_reconstructs_scheduler_and_scaler_absent() -> None:
    trainer = _build_resume_trainer(with_scheduler=True, scaler_enabled=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_dir = os.path.join(tmpdir, "checkpoint_5")
        os.makedirs(ckpt_dir, exist_ok=True)

        # Save model and optimizer state
        save_weights(trainer.model, ckpt_dir)
        torch.save(trainer.optimizer.state_dict(), os.path.join(ckpt_dir, "optimizer.pt"))
        # Persist training metadata but omit scheduler/scaler states
        torch.save({"step": 5, "total_pflops": 123.0}, os.path.join(ckpt_dir, "training_state.pt"))

        # Change model weights to verify they are restored
        with torch.no_grad():
            for p in trainer.model.parameters():
                p.add_(1.0)

        resume_step = trainer._load_checkpoint(ckpt_dir, device="cpu")

        # Scheduler state missing: it should be reconstructed at last_epoch=step-1
        assert resume_step == 5
        assert trainer.lr_scheduler is not None
        assert trainer.lr_scheduler.last_epoch == 4
        assert trainer.total_pflops == 123.0
        # Model weights should match the checkpoint contents
        from safetensors.torch import load_file
        loaded_state = load_file(os.path.join(ckpt_dir, "model.safetensors"), device="cpu")
        for name, param in trainer.model.state_dict().items():
            assert torch.allclose(param, loaded_state[name])


def test_the_split_step_count_survives_a_resume() -> None:
    trainer = _build_resume_trainer(with_scheduler=True, scaler_enabled=False)
    trainer.model.save = lambda directory, errors="ignore": (os.makedirs(directory, exist_ok=True),  # type: ignore[attr-defined]
                                                             save_weights(trainer.model, directory))
    with tempfile.TemporaryDirectory() as tmpdir, mock.patch("flash_ansr.train.train.save_config"), \
            mock.patch("flash_ansr.train.train.load_config", return_value={}):
        trainer.n_split_steps = 7
        trainer._save_checkpoint(5, tmpdir)
        trainer.n_split_steps = 0
        trainer._load_checkpoint(os.path.join(tmpdir, "checkpoint_5"), device="cpu")
        assert trainer.n_split_steps == 7

        # A checkpoint written before the count existed resumes at 0.
        state_path = os.path.join(tmpdir, "checkpoint_5", "training_state.pt")
        torch.save({"step": 5, "total_pflops": 0.0}, state_path)
        trainer._load_checkpoint(os.path.join(tmpdir, "checkpoint_5"), device="cpu")
        assert trainer.n_split_steps == 0


def test_run_training_uses_step_offset_for_resume_step_override() -> None:
    trainer = _build_resume_trainer(with_scheduler=False, scaler_enabled=False)
    trainer.num_workers = None
    trainer.decoder_max_seq_len = 8

    class _IterDataset:
        def iterate(self, steps: int, batch_size: int, num_workers: int | None, max_seq_len: int):
            for _ in range(steps):
                yield {"x_tensors": [], "y_tensors": [], "input_ids": [], "data_attn_mask": [], "labels": []}

        def shutdown(self) -> None:
            """The trainer releases both datasets' pools when it is done with them."""

    trainer.train_dataset = _IterDataset()

    trainer._setup_training_state = lambda device, verbose=False: None  # type: ignore[assignment]
    train_step_spy = mock.Mock()
    trainer._train_step = train_step_spy  # type: ignore[assignment]
    trainer._validate_step = lambda *args, **kwargs: None  # type: ignore[assignment]
    trainer._save_checkpoint = lambda *args, **kwargs: None  # type: ignore[assignment]

    trainer.run_training(
        steps=5,
        device="cpu",
        compile_mode=None,
        checkpoint_interval=None,
        checkpoint_directory=None,
        validate_interval=None,
        validate_size=None,
        validate_batch_size=1,
        resume_from=None,
        resume_step=3,
        verbose=False,
    )

    # Should have processed only the remaining 2 steps and start at global steps 3 and 4
    called_steps = [call.args[1] for call in train_step_spy.call_args_list]
    assert called_steps == [3, 4]


def test_resume_matches_baseline_loss_curve() -> None:
    torch.manual_seed(0)
    random.seed(0)

    total_steps = 64
    half_steps = total_steps // 2

    # Materialize real training batches once for reuse to make runs comparable.
    base_trainer = Trainer.from_config(get_path('configs', 'test', 'train.yaml'))
    batches: list[dict[str, torch.Tensor]] = []
    for batch in base_trainer.train_dataset.iterate(
            steps=total_steps,
            batch_size=base_trainer.batch_size,
            num_workers=base_trainer.num_workers,
            max_seq_len=base_trainer.decoder_max_seq_len):
        batches.append(copy.deepcopy(batch))

    def _run_training_with_batches(step_count: int, batches_slice: list[dict[str, torch.Tensor]],
                                   *, resume_from: str | None = None) -> tuple[list[float], list[float]]:
        # Keep initial weights deterministic across runs.
        torch.manual_seed(0)
        random.seed(0)

        trainer = Trainer.from_config(get_path('configs', 'test', 'train.yaml'))

        def _iter_batches(*_args, **_kwargs):  # type: ignore[override]
            for b in batches_slice:
                yield copy.deepcopy(b)

        trainer.train_dataset.iterate = _iter_batches  # type: ignore[assignment]

        logged_losses: list[float] = []
        logged_lrs: list[float] = []

        def _log_metrics(step, ce_loss, total_loss, total_gradient_norm, extra=None):  # type: ignore[override]
            logged_losses.append(ce_loss)
            logged_lrs.append(trainer.optimizer.param_groups[0]['lr'])

        trainer._log_metrics = _log_metrics  # type: ignore[assignment]
        trainer._validate_step = lambda *args, **kwargs: None  # type: ignore[assignment]

        trainer.run_training(
            steps=step_count,
            device="cpu",
            compile_mode=None,
            checkpoint_interval=None,
            checkpoint_directory=None,
            validate_interval=None,
            validate_size=None,
            validate_batch_size=1,
            resume_from=resume_from,
            resume_step=None,
            verbose=False,
        )

        return logged_losses, logged_lrs

    # Baseline: full uninterrupted run
    baseline_losses, baseline_lrs = _run_training_with_batches(total_steps, batches)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_dir = os.path.join(tmpdir, f"checkpoint_{half_steps}")

        # First half: run and write checkpoint manually using trainer's saver to preserve metadata
        torch.manual_seed(0)
        random.seed(0)
        first_half_trainer = Trainer.from_config(get_path('configs', 'test', 'train.yaml'))

        def _iter_first_half(*_args, **_kwargs):  # type: ignore[override]
            for b in batches[:half_steps]:
                yield copy.deepcopy(b)

        first_half_trainer.train_dataset.iterate = _iter_first_half  # type: ignore[assignment]
        first_half_trainer._log_metrics = lambda *args, **kwargs: None  # type: ignore[assignment]
        first_half_trainer._validate_step = lambda *args, **kwargs: None  # type: ignore[assignment]

        # Run half the steps and force a checkpoint at the end
        first_half_trainer.run_training(
            steps=half_steps,
            device="cpu",
            compile_mode=None,
            checkpoint_interval=None,
            checkpoint_directory=None,
            validate_interval=None,
            validate_size=None,
            validate_batch_size=1,
            resume_from=None,
            resume_step=None,
            verbose=False,
        )
        # Manually save checkpoint at half_steps
        first_half_trainer._save_checkpoint(step=half_steps, checkpoint_directory=tmpdir)

        # Resume for the second half using the saved checkpoint
        resumed_losses, resumed_lrs = _run_training_with_batches(total_steps, batches[half_steps:], resume_from=ckpt_dir)

    # The resumed loss trajectory should match the baseline's second half
    assert len(resumed_losses) == len(baseline_losses[half_steps:])
    for resumed, expected in zip(resumed_losses, baseline_losses[half_steps:]):
        torch.testing.assert_close(torch.tensor(resumed), torch.tensor(expected), rtol=1e-2, atol=5e-2)

    # Learning rate should align with baseline second half schedule
    assert len(resumed_lrs) == len(baseline_lrs[half_steps:])
    for resumed_lr, expected_lr in zip(resumed_lrs, baseline_lrs[half_steps:]):
        torch.testing.assert_close(torch.tensor(resumed_lr), torch.tensor(expected_lr), rtol=1e-6, atol=1e-8)


def test_a_checkpoint_is_marked_complete_only_after_every_file_is_written() -> None:
    # a job killed mid-save leaves a directory without the marker; the chained job resumes from the newest marked one
    from flash_ansr.train.train import CHECKPOINT_COMPLETE_MARKER

    trainer = _build_resume_trainer(with_scheduler=True, scaler_enabled=True)
    trainer.model.save = lambda directory, errors="ignore": (os.makedirs(directory, exist_ok=True),  # type: ignore[attr-defined]
                                                             save_weights(trainer.model, directory))
    with tempfile.TemporaryDirectory() as tmpdir, mock.patch("flash_ansr.train.train.save_config"), \
            mock.patch("flash_ansr.train.train.load_config", return_value={}):
        trainer._save_checkpoint(25, tmpdir)
        marker = os.path.join(tmpdir, "checkpoint_25", CHECKPOINT_COMPLETE_MARKER)
        assert open(marker).read().strip() == "25"
        real_save = torch.save

        def dies_at_training_state(obj, path, *a, **k):  # type: ignore[no-untyped-def]
            if path.endswith("training_state.pt"):
                raise OSError("Disk quota exceeded")
            return real_save(obj, path, *a, **k)

        with mock.patch("flash_ansr.train.train.torch.save", side_effect=dies_at_training_state):
            try:
                trainer._save_checkpoint(50, tmpdir)
            except OSError:
                pass
        assert os.path.isdir(os.path.join(tmpdir, "checkpoint_50"))
        assert not os.path.exists(os.path.join(tmpdir, "checkpoint_50", CHECKPOINT_COMPLETE_MARKER))
