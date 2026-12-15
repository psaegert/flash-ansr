"""Every training metric has its validation twin: ``train_X`` has ``val_X`` and ``ce_split/train/X`` has
``ce_split/val/X``, when training and validation draw the same circumstances (task blocks, conditioning).

Diagnostics of the optimizer and the stream have no validation meaning and no twin: the gradient norms, the learning
rate, the FLOPs count, the head's row norm and the stream counters (``data/``).
"""
import datetime
import shutil
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from flash_ansr import get_path
from flash_ansr.train import Trainer

DIAGNOSTICS = {"total_gradient_norm", "lr", "total_pflops", "head_row_norm_max"}
DIAGNOSTIC_PREFIXES = ("data/", "grad_norm/")
COMPLEXITY_BLOCK = """
complexity_block:
  p_present: 0.5
  forms: {exact: 1, spread: 1, bounds: 1}
  spread: {median: 20, log_sd: 1.0}
  bounds: {median: 20, log_sd: 1.0}
"""


def _twin(key: str) -> str | None:
    for train, val in (("ce_split/train/", "ce_split/val/"), ("train_", "val_")):
        if key.startswith(train):
            return val + key[len(train):]
    return None


def _logged_keys(directory: Path) -> tuple[set[str], set[str]]:
    logged: list[dict[str, Any]] = []
    with mock.patch("wandb.init"), mock.patch("wandb.log", lambda data, step=None: logged.append(dict(data))):
        Trainer.from_config(str(directory / "train.yaml")).run(
            project_name="metric-twins", entity="test", name=f"twins-{datetime.datetime.now():%H%M%S}",
            verbose=False, steps=2, device="cpu", checkpoint_interval=None, checkpoint_directory=None,
            wandb_mode="disabled", validate_size=4, validate_interval=1, num_workers=1, validate_num_workers=1)
    train = set().union(*(set(d) for d in logged if "train_ce_loss" in d))
    val = set().union(*(set(d) for d in logged if "val_ce_loss" in d))
    return train, val


@pytest.mark.parametrize("task_blocks", [False, True], ids=["plain", "complexity_block"])
def test_every_training_metric_has_its_validation_twin(tmp_path: Path, task_blocks: bool) -> None:
    directory = tmp_path / "configs"
    shutil.copytree(get_path("configs", "test"), directory)
    if task_blocks:
        for name in ("dataset_train.yaml", "dataset_val.yaml"):
            with open(directory / name, "a", encoding="utf-8") as handle:
                handle.write(COMPLEXITY_BLOCK)
    train, val = _logged_keys(directory)
    metrics = {key for key in train if key not in DIAGNOSTICS and not key.startswith(DIAGNOSTIC_PREFIXES)}
    assert all(_twin(key) is not None for key in metrics), sorted(k for k in metrics if _twin(k) is None)
    assert {_twin(key) for key in metrics} <= val, sorted({_twin(key) for key in metrics} - val)
    assert "ce_split/train/expression/anchor" in metrics            # logged with and without task blocks
    if task_blocks:
        assert "train_ce_expression" in metrics
    # And the other way round: validation logs nothing training has no twin for.
    untwinned = {key for key in val if key.startswith(("val_", "ce_split/val/"))} - {_twin(key) for key in metrics}
    assert untwinned <= {"val_loss"} - {_twin(key) for key in metrics}, sorted(untwinned)
