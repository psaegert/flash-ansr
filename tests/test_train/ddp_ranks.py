"""One process of the data-parallel tests (``test_ddp.py``): a rank of a gloo job, or the single-process reference.

    python ddp_ranks.py <scenario> <out_dir> <options as JSON>

The test starts one process per rank with the environment ``torchrun`` sets (``WORLD_SIZE``, ``RANK``,
``LOCAL_RANK``, ``MASTER_ADDR``, ``MASTER_PORT``); without ``WORLD_SIZE`` the process is the single-process
reference. Each process writes ``rank<r>.pt`` to ``out_dir``.

Every scenario uses the T8.3 golden fixture's small model and its stored training batch (8 sequences), with dropout
and the pre-encoder noise off, so one process at the whole batch and N ranks at their shares compute the same step up
to summation order. Both draw from the global generator in an order set by the batch layout (and each rank draws its
own), so no split of the batch could reproduce the single-process draws.
"""
from __future__ import annotations

import collections
import copy
import dataclasses
import functools
import hashlib
import importlib.util
import json
import os
import random
import signal
import sys
from typing import Any

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
_SPEC = importlib.util.spec_from_file_location("make_golden_t83", os.path.join(HERE, "..", "data", "make_golden_t83.py"))
assert _SPEC is not None and _SPEC.loader is not None
kit = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(kit)


def make_trainer(config_dir: str, batch_size: int = kit.TRAIN_BATCH, randomness: bool = False,
                 optimizer: str | None = None, val_dataset: str | None = None) -> Any:
    """The golden fixture's small trainer (fp32, constant learning rate) at global batch ``batch_size``; dropout and
    the pre-encoder noise off unless ``randomness``; ``optimizer="AdamW"`` replaces the recipe's AdaMuon. Its
    metrics go to a list, not to W&B."""
    from flash_ansr.train.train import Trainer
    with open(os.path.join(config_dir, "train.yaml")) as handle:
        config = yaml.safe_load(handle)
    model_config = kit.small_model_config()
    if not randomness:
        model_config["encoder_dropout"] = 0.0
        model_config["decoder_dropout"] = 0.0
        model_config["pre_encoder_noise_scale"] = 0.0
    config["model"] = model_config
    config["lr_schedule"] = [[0, kit.TRAIN_LR], [1_000, kit.TRAIN_LR]]
    if optimizer == "AdamW":
        config["optimizer"] = {"name": "AdamW", "kwargs": {"lr": 1, "weight_decay": 0.01, "betas": [0.9, 0.95]}}
    elif optimizer is not None:
        raise ValueError(optimizer)
    config["batch_size"] = batch_size
    config["train_dataset"] = os.path.join(config_dir, "dataset_train.yaml")
    config["val_dataset"] = val_dataset or os.path.join(config_dir, "dataset_val.yaml")
    config["num_workers"] = 1
    config["validate_num_workers"] = 1
    os.environ["FLASH_ANSR_AMP_DTYPE"] = "fp32"
    trainer = Trainer.from_config(config)
    kit.seed_parameters(trainer.model)
    capture_logs(trainer, [])
    return trainer


def golden_batch() -> dict[str, Any]:
    """The golden fixture's stored training batch, without the keys a cut removed."""
    batch = torch.load(kit.GOLDEN_PATH, weights_only=True)["train_batch"]
    return {key: value for key, value in batch.items() if key not in kit.DROPPED_BATCH_KEYS}


def rows(batch: dict[str, Any], indices: list[int]) -> dict[str, Any]:
    return {key: kit._rows(value, indices) for key, value in batch.items()}


def shard(order: list[int], rank: int, world_size: int) -> list[int]:
    """Rank ``rank``'s contiguous share of ``order``."""
    per_rank = len(order) // world_size
    return order[rank * per_rank:(rank + 1) * per_rank]


def capture_logs(trainer: Any, logged: list[dict[str, float]]) -> None:
    def capture(step: int, ce_loss: float, total_loss: float, total_gradient_norm: Any,
                extra: dict[str, float] | None = None) -> None:
        entry = {"step": float(step), "ce": float(ce_loss), "loss": float(total_loss),
                 "grad_norm": float(total_gradient_norm)}
        entry.update({key: float(value) for key, value in (extra or {}).items()})
        logged.append(entry)

    trainer._log_metrics = capture


def capture_first_gradients(trainer: Any, grads: dict[str, torch.Tensor]) -> None:
    """Record every parameter's gradient (``None`` as absent) the first time the optimizer steps."""
    step_optimizer = trainer.optimizer.step

    def record_then_step(*args: Any, **kwargs: Any) -> Any:
        if not grads:
            for name, parameter in trainer.model.named_parameters():
                if parameter.grad is not None:
                    grads[name] = parameter.grad.detach().clone()
        return step_optimizer(*args, **kwargs)

    trainer.optimizer.step = record_then_step


def train_steps(trainer: Any, batch: dict[str, Any], indices: list[int], first: int, count: int) -> None:
    for step in range(first, first + count):
        trainer._train_step(rows(batch, indices), step)


def parameters(trainer: Any) -> dict[str, torch.Tensor]:
    return {name: parameter.detach().clone() for name, parameter in trainer.model.named_parameters()}


def normalize_by_own_shard(trainer: Any) -> None:
    """The negative control of the gradient check: each rank normalizes its losses by its own shard's counts (times
    the number of ranks, which DDP's average divides out), so the step trains the mean of the ranks' means, not the
    batch's mean. The counts are taken without the all-reduce."""
    from flash_ansr.train import train as train_module

    step_counts = type(trainer)._step_counts

    def own_shard_counts(micro_batches: list[dict[str, Any]]) -> torch.Tensor:
        reduce = train_module.all_reduce_sum_
        train_module.all_reduce_sum_ = lambda tensor, dist: tensor.mul_(dist.world_size)
        try:
            return step_counts(trainer, micro_batches)
        finally:
            train_module.all_reduce_sum_ = reduce

    trainer._step_counts = own_shard_counts


def scenario_step(options: dict[str, Any], rank: int, world_size: int) -> dict[str, Any]:
    """``steps`` training steps on the golden batch, each rank on its share of ``order``."""
    trainer = make_trainer(options["config_dir"], optimizer=options.get("optimizer"))
    if options.get("accumulation", 1) != 1:
        trainer.gradient_accumulation_steps = options["accumulation"]
    if options.get("per_rank_means"):
        normalize_by_own_shard(trainer)
    logged: list[dict[str, float]] = []
    grads: dict[str, torch.Tensor] = {}
    capture_logs(trainer, logged)
    capture_first_gradients(trainer, grads)
    trainer._setup_training_state("cpu", verbose=False)
    order = options.get("order", list(range(kit.TRAIN_BATCH)))
    batch = golden_batch()
    try:
        train_steps(trainer, batch, shard(order, rank, world_size), 0, options["steps"])
    finally:
        trainer._release_datasets()
    return {"params": parameters(trainer), "logged": logged, "grads": grads,
            "total_pflops": trainer.total_pflops}


def scenario_newton_schulz(options: dict[str, Any], rank: int, world_size: int) -> dict[str, Any]:
    """One AdaMuon step of the small model from gradients drawn the same on every rank."""
    from flash_ansr.train.distributed import init_from_env
    from flash_ansr.train.optimizers import build_optimizer
    with open(os.path.join(options["config_dir"], "train.yaml")) as handle:
        spec = yaml.safe_load(handle)["optimizer"]
    model = kit.small_model()
    generator = torch.Generator().manual_seed(7)
    for parameter in model.parameters():
        parameter.grad = torch.randn(parameter.shape, generator=generator)
    optimizer = build_optimizer(spec, model)
    optimizer.dist = init_from_env("cpu")
    optimizer.step()
    return {"params": {name: parameter.detach().clone() for name, parameter in model.named_parameters()}}


def scenario_save(options: dict[str, Any], rank: int, world_size: int) -> dict[str, Any]:
    """``steps`` steps, then a checkpoint in ``checkpoint_directory`` (written by rank 0)."""
    trainer = make_trainer(options["config_dir"], optimizer=options.get("optimizer"))
    trainer._setup_training_state("cpu", verbose=False)
    batch = golden_batch()
    try:
        train_steps(trainer, batch, shard(list(range(kit.TRAIN_BATCH)), rank, world_size), 0, options["steps"])
        trainer._save_checkpoint(options["steps"], options["checkpoint_directory"])
    finally:
        trainer._release_datasets()
    return {"params": parameters(trainer)}


def scenario_resume(options: dict[str, Any], rank: int, world_size: int) -> dict[str, Any]:
    """Resume from ``checkpoint``, then ``steps`` more steps."""
    trainer = make_trainer(options["config_dir"], batch_size=options.get("batch_size", kit.TRAIN_BATCH),
                           optimizer=options.get("optimizer"))
    trainer._setup_training_state("cpu", verbose=False)
    batch = golden_batch()
    try:
        first = trainer._load_checkpoint(options["checkpoint"], device="cpu")
        loaded = {"params": parameters(trainer), "optimizer": copy.deepcopy(trainer.optimizer.state_dict())}
        train_steps(trainer, batch, shard(list(range(kit.TRAIN_BATCH)), rank, world_size), first, options["steps"])
    finally:
        trainer._release_datasets()
    return {"params": parameters(trainer), "first": first, "loaded": loaded}


def scenario_validate(options: dict[str, Any], rank: int, world_size: int) -> dict[str, Any]:
    """One validation pass over the golden batch as fixed batches of 2, each rank on its share."""
    trainer = make_trainer(options["config_dir"])
    trainer.z_loss_weight = 1e-4
    logged: dict[str, float] = {}

    def capture(step: int, val_ce_loss: float, extra: dict[str, float] | None = None) -> None:
        logged.update({"val_ce_loss": float(val_ce_loss)})
        logged.update({key: float(value) for key, value in (extra or {}).items()})

    trainer._log_validation_metrics = capture
    trainer._setup_training_state("cpu", verbose=False)
    batch = golden_batch()
    mine = shard(list(range(kit.TRAIN_BATCH)), rank, world_size)
    batch_size = options["batch_size"]
    pieces = [rows(batch, mine[start:start + batch_size]) for start in range(0, len(mine), batch_size)]

    def iterate(size: int | None = None, **_: Any) -> Any:
        assert size == len(mine), (size, len(mine))
        yield from pieces

    trainer.val_dataset.iterate = iterate
    try:
        trainer._validate_step(1, kit.TRAIN_BATCH, batch_size, verbose=False)
    finally:
        trainer._release_datasets()
    return {"logged": logged}


def scenario_draws(options: dict[str, Any], rank: int, world_size: int) -> dict[str, Any]:
    """What the training forward draws after setup, with every process first seeded to ``seed``: the pre-encoder
    noise and dropout masks of one training-mode forward pass (its logits), the next values of the global generator,
    and with ``cuda`` those of the CUDA generator."""
    from flash_ansr.data.error_bars import assemble_data
    torch.manual_seed(options["seed"])
    trainer = make_trainer(options["config_dir"], randomness=True)
    trainer._setup_training_state("cpu", verbose=False)
    try:
        batch = trainer.train_dataset.collate(rows(golden_batch(), [0, 1]), device=trainer.device)
        data = assemble_data(batch["x_tensors"], batch["y_tensors"], batch.get("err_tensors"),
                             error_bars=bool(getattr(trainer.model, "encoder_error_bars", False)))
        trainer.model.train()
        with torch.no_grad():
            logits = trainer.model(batch["input_ids"], data, input_num=batch.get("input_num"),
                                   data_attn_mask=batch["data_attn_mask"],
                                   condition_mask=batch.get("condition_mask"))
        result = {"logits": logits.detach().clone(), "draws": torch.rand(16)}
        if options.get("cuda"):
            result["cuda_draws"] = torch.rand(16, device="cuda").cpu()
    finally:
        trainer._release_datasets()
    return result


def fingerprint(batch: dict[str, Any]) -> tuple[str, str]:
    """A batch's skeletons (in order) and a digest of its support points."""
    x = batch["x_tensors"]
    x = x.detach().cpu().contiguous().numpy() if torch.is_tensor(x) else np.ascontiguousarray(x)
    return repr([tuple(skeleton) for skeleton in batch["skeleton_hash"]]), hashlib.sha1(x.tobytes()).hexdigest()


def from_every_worker(batches: Any, dataset: Any, workers: int, per_worker: int = 2,
                      cap: int = 200) -> list[tuple[str, str, int]]:
    """Fingerprints and producing worker of the batches a stream yields, until every worker has filled
    ``per_worker`` of them (or ``cap`` batches): which worker fills a slot depends on timing, so a fixed count could
    come from one worker alone."""
    drawn: list[tuple[str, str, int]] = []
    for batch in batches:
        drawn.append((*fingerprint(batch), int(dataset.last_batch_worker)))
        counts = collections.Counter(worker for *_, worker in drawn)
        if all(counts[worker] >= per_worker for worker in range(workers)) or len(drawn) >= cap:
            break
    return drawn


def scenario_streams(options: dict[str, Any], rank: int, world_size: int) -> dict[str, Any]:
    """Training and validation batches drawn by the trainer's own streams (global ``batch_size``,
    ``num_workers`` workers each) until every worker has filled two, as fingerprints with the producing worker, and
    the seeds of all batches the two streams asked for. Every rank first puts the generators it has for everybody's use
    (``random``, numpy's, torch's) in the same state. With ``shared_seed`` every worker of every rank gets the seed
    ``(0, 0)``: streams that repeat each other."""
    trainer = make_trainer(options["config_dir"], batch_size=options["batch_size"])
    workers = options["num_workers"]
    trainer.num_workers = workers
    trainer.validate_num_workers = workers
    trainer._setup_training_state("cpu", verbose=False)
    if options.get("shared_seed"):
        from flash_ansr.data import streaming

        def same_seed(config: Any, **changes: Any) -> Any:
            if changes.get("seed") is not None:
                changes["seed"] = (changes["seed"][0], 0)
            return dataclasses.replace(config, **changes)

        streaming.replace = same_seed  # type: ignore[assignment]
        for dataset in (trainer.train_dataset, trainer.val_dataset):
            dataset.iterate = functools.partial(dataset.iterate, seed=0)
    seeds: list[int | None] = []

    def record_seeds(pool: Any) -> None:
        submit = pool._submit

        def recording(worker: int, job: tuple[int, int | None]) -> None:
            seeds.append(job[1])
            submit(worker, job)

        pool._submit = recording

    for dataset in (trainer.train_dataset, trainer.val_dataset):
        record_seeds(dataset._stream)
    for seed in (random.seed, np.random.seed, torch.manual_seed):
        seed(0)
    cap = 200
    try:
        train = from_every_worker(trainer._training_batches(cap), trainer.train_dataset, workers, cap=cap)
        val_batch = options["val_batch_size"]
        val = from_every_worker(trainer._validation_batches(cap * val_batch, val_batch), trainer.val_dataset,
                                workers, cap=cap)
    finally:
        trainer._release_datasets()
    return {"train": train, "val": val, "seeds": seeds}


def scenario_fixed_val(options: dict[str, Any], rank: int, world_size: int) -> dict[str, Any]:
    """Two validation passes over the fixed set ``val_dataset`` names, ``workers`` workers per rank, batches of
    ``batch_size``: each pass's per-example record, logged metrics and the number of batches this rank served; the
    second pass's record is also written to ``out_dir`` (rank 0)."""
    trainer = make_trainer(options["config_dir"], val_dataset=options["val_dataset"])
    trainer.validate_num_workers = options["workers"]
    logged: list[dict[str, float]] = []
    served = [0]
    validation_batches = trainer._validation_batches

    def counted(size: Any, batch_size: int) -> Any:
        for batch in validation_batches(size, batch_size):
            served[0] += 1
            yield batch

    trainer._validation_batches = counted  # type: ignore[method-assign]

    def capture(step: int, val_ce_loss: float, extra: dict[str, float] | None = None) -> None:
        logged.append({"val_ce_loss": float(val_ce_loss), **{k: float(v) for k, v in (extra or {}).items()}})

    trainer._log_validation_metrics = capture
    trainer._setup_training_state("cpu", verbose=False)
    records, batches = [], []
    try:
        for step in (1, 2):
            trainer._val_record_directory = options["out_dir"] if step == 2 else None
            served[0] = 0
            trainer._validate_step(step, None, options["batch_size"], verbose=False)
            records.append({key: value.copy() for key, value in trainer.last_val_per_example.items()})
            batches.append(served[0])
    finally:
        trainer._release_datasets()
    return {"records": records, "logged": logged, "batches": batches}


def scenario_lost_worker(options: dict[str, Any], rank: int, world_size: int) -> dict[str, Any]:
    """A run of the trainer over ``steps`` steps, with a validation pass halfway and at the end. In rank ``loses`` one
    worker of the ``stream``, training or validation, is killed in the middle of a batch (``worker_deaths.py``). A run
    that waits for the lost batch is ended by SIGALRM, ``deadline_s`` after its last step."""
    trainer = make_trainer(options["config_dir"], optimizer="AdamW")
    logged: list[dict[str, float]] = []
    capture_logs(trainer, logged)
    steps: list[int] = []
    train_step = trainer._train_step

    def counted(batch: dict[str, Any], step: int, **settings: Any) -> None:
        train_step(batch, step, **settings)
        steps.append(step)
        signal.alarm(options["deadline_s"])

    trainer._train_step = counted
    died: list[int] = []
    if rank == options["loses"]:
        sys.path.append(os.path.dirname(HERE))  # the workers import the module by its name
        import worker_deaths
        directory = os.path.join(options["out_dir"], f"deaths{rank}")
        os.makedirs(directory)
        if options["stream"] == "training":
            worker_deaths.set_plan(directory, "draw", nth=6)
        else:   # the training worker runs by the first validation pass, so the plan is for the validation worker
            validate_step = trainer._validate_step

            def planned(*args: Any, **settings: Any) -> None:
                trainer._validate_step = validate_step
                worker_deaths.set_plan(directory, "draw", nth=2)
                validate_step(*args, **settings)

            trainer._validate_step = planned
    signal.alarm(options["deadline_s"])
    trainer.run(project_name="test", entity="test", name="test", steps=options["steps"],
                validate_interval=options["steps"] // 2, validate_size=2 * world_size, validate_batch_size=2)
    if rank == options["loses"]:
        died = worker_deaths.died(directory)
    signal.alarm(0)
    return {"steps": steps, "params": parameters(trainer), "logged": logged, "died": died,
            "deaths": {"training": trainer.train_dataset.stream_counters["n_worker_deaths"],
                       "validation": trainer.val_dataset.stream_counters["n_worker_deaths"]}}


SCENARIOS = {"step": scenario_step, "newton_schulz": scenario_newton_schulz, "save": scenario_save,
             "resume": scenario_resume, "validate": scenario_validate, "draws": scenario_draws,
             "streams": scenario_streams, "fixed_val": scenario_fixed_val, "lost_worker": scenario_lost_worker}


def main() -> None:
    scenario, out_dir, raw = sys.argv[1], sys.argv[2], sys.argv[3]
    torch.set_num_threads(1)
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    result = SCENARIOS[scenario](json.loads(raw), rank, world_size)
    torch.save(result, os.path.join(out_dir, f"rank{rank}.pt"))
    if world_size > 1:
        import torch.distributed as dist
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
