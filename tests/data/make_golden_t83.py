"""Regenerate ``golden_t83.pt`` -- what the T8.3 recipe computes, frozen before the T8.3 code is pruned.

Run from the tree whose behaviour is to be frozen (CPU, one thread):

    python tests/data/make_golden_t83.py

Three records, each built from ``configs/v25.0-T8.3-120M`` as it stands:

- **stream:** the first ``STREAM_N`` sequences of a one-worker training stream at ``STREAM_SEED`` (holdout list off,
  as the census runs it). Per sequence: a hash of every integer tensor the collated batch carries, and the moments
  of every floating one.
- **model:** a small model with every T8.3 switch (only the widths shrunk, ``SMALL``), weights drawn per parameter
  NAME (so building the modules in another order, or dropping a module, leaves every other weight alone), run in
  eval mode on three of those sequences: logits, encoder memory, outlier-head scores, and a greedy decode with and
  without the key/value cache. The inputs are stored with the outputs, so the record does not move with the stream.
- **train:** one optimizer step of a ``Trainer`` built from the T8.3 train config around that small model, in fp32,
  on ``TRAIN_BATCH`` sequences of the stream's first batch (``train_indices``: the first ones, with a sequence whose
  conditioning is dropped swapped in when none of them is, so the step reaches every parameter, the null memory
  included): the loss terms, the gradient norm, and per parameter the sum and absolute sum of its change. Those
  sequences are stored with the record (``train_batch``), as the model inputs are.
  The stream record compares floating data by its moments, and another CPU's math library may round a drawn value
  differently in the last bit; with 64-bit input encoding that is a different input, which can move the gradient
  norm past the record's tolerance while the loss stays within it. Stored, the train record checks the training
  code alone, and the test ties the stored batch to the stream value by value, at the stream record's tolerance.

``tests/test_golden_t83.py`` compares the current code against the file. A change that is MEANT to move one of
these numbers regenerates the file in the same commit and says which record moved and why; a cut that renames or
drops a parameter or a batch key adds it to ``RENAMED`` / ``DROPPED`` / ``DROPPED_BATCH_KEYS`` below instead.

A real file with a ``__main__`` guard: the stream spawns its worker, which re-imports this module.
"""
from __future__ import annotations

import copy
import hashlib
import math
import os
import shutil
import sys
import tempfile
from typing import Any, Iterator

import torch
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
CONFIG_DIR = os.path.join(REPO_ROOT, "configs", "v25.0-T8.3-120M")
GOLDEN_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden_t83.pt")
if os.path.join(REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

STREAM_SEED = 20261212
STREAM_N = 256
STREAM_BATCH = 32
MAX_SEQ_LEN = 256
MODEL_ROWS = 3
MODEL_POINTS = 64
DECODE_LEN = 24
TRAIN_BATCH = 8
TRAIN_LR = 1e-3

#: The T8.3 model with only its widths shrunk; every switch stays as the recipe sets it.
SMALL = {
    "encoder_dim": 32, "encoder_n_heads": 2, "encoder_n_isab": 1, "encoder_n_sab": 1,
    "encoder_n_inducing_points": 8, "encoder_n_seeds": 8, "encoder_ffn_hidden_dim": 64,
    "decoder_input_dim": 32, "decoder_model_dim": 32, "decoder_n_heads": 2, "decoder_n_layers": 2,
    "decoder_ffn_hidden_dim": 64,
}

#: Current parameter name -> the name its golden weight was drawn under (a cut that renames a module).
RENAMED: dict[str, str] = {}
#: Golden parameter names a cut removed, each with the reason (a module that no T8.3 output reads).
DROPPED: dict[str, str] = {}
#: The train step must reach every parameter: each one's gradient (each output slice of a fused projection, see
#: ``FUSED``) exceeds this fraction of the step's total gradient norm. A parameter no output reads has none, and one
#: whose gradient is zero in exact arithmetic carries rounding noise only, which AdamW's first step normalizes into a
#: full-size change: a key bias that softmax cancels measured 1e-11 to 7e-10 of the total, the smallest real
#: gradient 1.5e-4.
GRADIENT_FLOOR = 1e-6
#: Fused projections, by parameter-name suffix: their output slices in forward order (query, key, value).
FUSED: dict[str, tuple[str, ...]] = {"w_qkv.weight": ("q", "k", "v"), "w_kv.weight": ("k", "v")}

#: Golden batch keys a cut removed, each with the reason (a buffer no trainer reads).
DROPPED_BATCH_KEYS: dict[str, str] = {
    "residual": "per-point observed-minus-clean residual buffer; no trainer read it",
}


def stream_config_dir(work: str) -> str:
    """Copy the T8.3 configs to ``work`` with the holdout list off (the launch kit fills it in)."""
    for name in os.listdir(CONFIG_DIR):
        shutil.copy(os.path.join(CONFIG_DIR, name), work)
    path = os.path.join(work, "catalog_train.yaml")
    with open(path) as handle:
        catalog = yaml.safe_load(handle)
    catalog["holdout_pools"] = []
    with open(path, "w") as handle:
        yaml.safe_dump(catalog, handle, sort_keys=False)
    return work


def small_model_config() -> dict[str, Any]:
    with open(os.path.join(CONFIG_DIR, "model.yaml")) as handle:
        config = yaml.safe_load(handle)
    config.update(SMALL)
    config["tokenizer"] = os.path.join(CONFIG_DIR, "tokenizer.yaml")
    return config


def _name_seed(name: str) -> int:
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little") % (2 ** 63)


def seed_parameters(model: torch.nn.Module) -> None:
    """Draw every parameter from a generator seeded by its (golden) name: matrices ~ N(0, 1/fan_in), biases
    ~ N(0, 0.02^2), other vectors (norm gains) ~ 1 + N(0, 0.1^2)."""
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            generator = torch.Generator().manual_seed(_name_seed(RENAMED.get(name, name)))
            noise = torch.randn(parameter.shape, generator=generator, dtype=torch.float32)
            if parameter.ndim >= 2:
                value = noise / math.sqrt(parameter.shape[-1])
            elif name.endswith("bias"):
                value = 0.02 * noise
            else:
                value = 1.0 + 0.1 * noise
            parameter.copy_(value.to(parameter.dtype))


def small_model() -> Any:
    from flash_ansr.model import FlashANSRModel
    model = FlashANSRModel.from_config(small_model_config())
    seed_parameters(model)
    return model


def _sha(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _moments(tensor: torch.Tensor) -> list[float]:
    """Count of entries, of NaN, of +-inf, then the sum and sum of squares of the finite ones (float64)."""
    values = tensor.detach().cpu().to(torch.float64).reshape(-1)
    kept = values[torch.isfinite(values)]
    return [float(values.numel()), float(torch.isnan(values).sum()), float(torch.isinf(values).sum()),
            float(kept.sum()), float((kept * kept).sum())]


def stream_batches(config_dir: str, n: int, batch_size: int) -> Iterator[tuple[Any, dict[str, Any]]]:
    """Raw batches of the one-worker seeded T8.3 training stream, with the dataset that collates them."""
    from flash_ansr.data import FlashANSRDataset
    dataset = FlashANSRDataset.from_config(os.path.join(config_dir, "dataset_train.yaml"))
    with dataset:
        for batch in dataset.iterate(steps=(n + batch_size - 1) // batch_size, batch_size=batch_size,
                                     num_workers=1, seed=STREAM_SEED, max_seq_len=MAX_SEQ_LEN):
            yield dataset, batch


def stream_record(config_dir: str) -> tuple[dict[str, Any], dict[str, Any], Any]:
    """The stream record, the first raw batch (for the model and train records) and the dataset that collates it."""
    integer: dict[str, list[str]] = {}
    floating: dict[str, list[list[float]]] = {}
    other: set[str] = set()
    first: dict[str, Any] | None = None
    dataset = None
    for dataset, batch in stream_batches(config_dir, STREAM_N, STREAM_BATCH):
        if first is None:
            # The batch's tensors are views of the pool's shared buffers, which the next batch overwrites.
            first = {key: (value.clone() if isinstance(value, torch.Tensor) else copy.deepcopy(value))
                     for key, value in batch.items()}
        collated = dataset.collate(batch, device=torch.device("cpu"))
        for key in sorted(collated):
            value = collated[key]
            if not isinstance(value, torch.Tensor):
                other.add(key)
                continue
            for row in range(value.shape[0]):
                if value.is_floating_point():
                    floating.setdefault(key, []).append(_moments(value[row]))
                else:
                    integer.setdefault(key, []).append(_sha(value[row]))
    assert first is not None
    record = {"seed": STREAM_SEED, "n": STREAM_N, "integer": integer,
              "floating": {key: torch.tensor(rows, dtype=torch.float64) for key, rows in floating.items()},
              "other_keys": sorted(other)}
    return record, first, dataset


def model_inputs(dataset: Any, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Three sequences of the first stream batch, each cut to its first ``MODEL_POINTS`` points."""
    from flash_ansr.data.error_bars import assemble_data
    rows = {key: value[:MODEL_ROWS] for key, value in batch.items()}
    collated = dataset.collate(rows, device=torch.device("cpu"))
    data = assemble_data(collated["x_tensors"], collated["y_tensors"], collated.get("err_tensors"),
                         error_bars=bool(small_model_config().get("encoder_error_bars", False)))
    return {
        "input_ids": collated["input_ids"].clone(),
        "data": data[:, :MODEL_POINTS].clone(),
        "data_attn_mask": collated["data_attn_mask"][:, :MODEL_POINTS].clone(),
        "condition_mask": torch.tensor([True, False, True][:MODEL_ROWS]),
    }


def model_record(inputs: dict[str, torch.Tensor]) -> dict[str, Any]:
    model = small_model()
    model.eval()
    with torch.no_grad():
        logits = model(inputs["input_ids"], inputs["data"], data_attn_mask=inputs["data_attn_mask"],
                       condition_mask=inputs["condition_mask"])
        outlier = model.outlier_head(model.point_representations).squeeze(-1)
        memory = model._create_memory(inputs["data"], inputs["data_attn_mask"])
        greedy: dict[str, list[list[int]]] = {}
        for use_cache in (False, True):
            sequences = []
            for row in range(inputs["data"].shape[0]):
                n_points = int(inputs["data_attn_mask"][row].sum())
                drawn, _ = model.sample_top_kp(inputs["data"][row, :n_points], draws=1, top_k=1,
                                               max_len=DECODE_LEN, valid_only=False, simplify=False, unique=False,
                                               use_cache=use_cache, static_decode=False, return_raw=True)
                sequences.append([int(token) for token in drawn[0]])
            greedy["cached" if use_cache else "uncached"] = sequences
    return {"logits": logits, "memory": memory, "outlier_scores": outlier, "greedy": greedy}


def small_trainer(config_dir: str) -> Any:
    """A Trainer from the T8.3 train config around the small model, fp32, constant learning rate."""
    from flash_ansr.train.train import Trainer
    with open(os.path.join(config_dir, "train.yaml")) as handle:
        config = yaml.safe_load(handle)
    config["model"] = small_model_config()
    config["lr_schedule"] = [[0, TRAIN_LR], [1_000, TRAIN_LR]]
    config["batch_size"] = TRAIN_BATCH
    config["train_dataset"] = os.path.join(config_dir, "dataset_train.yaml")
    config["val_dataset"] = os.path.join(config_dir, "dataset_val.yaml")
    config["num_workers"] = 1
    config["validate_num_workers"] = 1
    previous = os.environ.get("FLASH_ANSR_AMP_DTYPE")
    os.environ["FLASH_ANSR_AMP_DTYPE"] = "fp32"
    try:
        trainer = Trainer.from_config(config)
    finally:
        if previous is None:
            os.environ.pop("FLASH_ANSR_AMP_DTYPE")
        else:
            os.environ["FLASH_ANSR_AMP_DTYPE"] = previous
    seed_parameters(trainer.model)
    return trainer


def _plain(value: Any) -> Any:
    """``value`` with numpy scalars as Python numbers (the file loads with ``weights_only=True``)."""
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_plain(item) for item in value)
    item = getattr(value, "item", None)
    return item() if callable(item) and type(value).__module__ == "numpy" else copy.deepcopy(value)


def train_indices(batch: dict[str, Any]) -> list[int]:
    """The rows of a stream batch the train record uses: the first ``TRAIN_BATCH``, with the last swapped for the
    batch's first sequence whose conditioning is dropped when none of them is one (only such a sequence reaches the
    null memory)."""
    conditioned = [bool(value) for value in batch["condition_mask"]]
    indices = list(range(TRAIN_BATCH))
    if all(conditioned[:TRAIN_BATCH]):
        dropped = [row for row, flag in enumerate(conditioned) if not flag]
        if not dropped:
            raise ValueError("the stream's first batch has no sequence with its conditioning dropped")
        indices[-1] = dropped[0]
    return indices


def _rows(value: Any, indices: list[int]) -> Any:
    if isinstance(value, torch.Tensor):
        return value[torch.tensor(indices)]
    if isinstance(value, (list, tuple)):
        return type(value)(value[index] for index in indices)
    return value[indices]


def train_rows(batch: dict[str, Any]) -> dict[str, Any]:
    """The ``train_indices`` rows of a stream batch, copied, with numpy scalars as Python numbers."""
    indices = train_indices(batch)
    return {key: _plain(_rows(value, indices)) for key, value in batch.items()}


def gradient_norms(model: torch.nn.Module) -> tuple[dict[str, float], list[str]]:
    """The gradient norm of every parameter, of each output slice for a fused projection (``name[q]``, ...), and
    the names of the parameters without a gradient."""
    norms: dict[str, float] = {}
    missing: list[str] = []
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            missing.append(name)
            continue
        gradient = parameter.grad.detach().to(torch.float64)
        labels = next((parts for suffix, parts in FUSED.items() if name.endswith(suffix)), None)
        if labels is None:
            norms[name] = float(gradient.norm())
        else:
            for label, part in zip(labels, gradient.chunk(len(labels), dim=0)):
                norms[f"{name}[{label}]"] = float(part.norm())
    return norms, missing


def train_record(config_dir: str, batch: dict[str, Any]) -> dict[str, Any]:
    trainer = small_trainer(config_dir)
    logged: dict[str, float] = {}

    def capture(step: int, ce_loss: float, total_loss: float, total_gradient_norm: Any,
                extra: dict[str, float] | None = None) -> None:
        logged.update({"ce": float(ce_loss), "loss": float(total_loss), "grad_norm": float(total_gradient_norm)})
        for key in ("train_outlier_loss", "train_z_loss", "train_log_z"):
            if extra and key in extra:
                logged[key] = float(extra[key])

    trainer._log_metrics = capture
    grad: dict[str, float] = {}
    no_grad: list[str] = []
    try:
        trainer._setup_training_state("cpu", verbose=False)
        step_optimizer = trainer.optimizer.step

        def read_gradients_then_step(*args: Any, **kwargs: Any) -> Any:
            # Read-only: the gradients the optimizer is about to use (for the gradient check; not stored).
            norms, missing = gradient_norms(trainer.model)
            grad.update(norms)
            no_grad.extend(missing)
            return step_optimizer(*args, **kwargs)

        trainer.optimizer.step = read_gradients_then_step
        before = {name: parameter.detach().clone() for name, parameter in trainer.model.named_parameters()}
        rows = {key: value[:TRAIN_BATCH] for key, value in batch.items()}
        torch.manual_seed(0)
        trainer._train_step(rows, 0)
        delta = {}
        for name, parameter in trainer.model.named_parameters():
            change = (parameter.detach() - before[name]).to(torch.float64)
            delta[name] = [float(change.sum()), float(change.abs().sum())]
    finally:
        trainer._release_datasets()
    return {"logged": logged, "delta": delta, "grad": grad, "no_grad": no_grad}


def build() -> dict[str, Any]:
    torch.set_num_threads(1)
    work = tempfile.mkdtemp(prefix="golden_t83_")
    try:
        config_dir = stream_config_dir(work)
        stream, first, dataset = stream_record(config_dir)
        inputs = model_inputs(dataset, first)
        train_batch = train_rows(first)
        train = train_record(config_dir, train_batch)
        return {"format": 2, "stream": stream, "model_inputs": inputs, "model": model_record(inputs),
                "train_indices": train_indices(first), "train_batch": train_batch,
                "train": {"logged": train["logged"], "delta": train["delta"]}}
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    golden = build()
    torch.save(golden, GOLDEN_PATH)
    print(f"wrote {GOLDEN_PATH}: {golden['stream']['n']} sequences, logits {tuple(golden['model']['logits'].shape)}, "
          f"loss {golden['train']['logged']['loss']:.6f}")
