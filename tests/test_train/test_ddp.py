"""Data-parallel training against one process, on CPU gloo ranks.

Each case runs ``ddp_ranks.py`` once per rank, with the environment ``torchrun`` sets, and compares the ranks'
results with the single-process run of the same scenario: the T8.3 golden fixture's small model (dropout and
pre-encoder noise off) on its stored training batch of 8 sequences, split evenly over the ranks. A separate case checks
that with both on, each rank draws its own.

Tolerances, fixed before the first run: parameters within rtol 1e-5 (atol 1e-6), the first step's gradients within
rtol 1e-4 (atol 1e-6 of the tensor's largest gradient), Newton-Schulz updates within 2^-8 of the largest update (one
bfloat16 rounding step), validation metrics within 1e-6 relative. Ranks must agree with each other bit for bit.

Trajectories (parameters and logged values over several steps) are compared across world sizes under AdamW. AdaMuon
orthogonalizes sign(momentum), and part of an attention key projection's gradient is rounding noise (softmax cancels
the component shared by all positions), so a different order of summation, such as another world size, can flip such
a sign and move that matrix's whole update at the scale of the learning rate. Its data-parallel parts are checked
where they are well posed: the first step's gradients, the ranks' identical state, the sharded Newton-Schulz, and a
checkpoint that resumes bit for bit at its own world size and loads the same state at another.
"""
from __future__ import annotations

import importlib.util
import json
import os
import socket
import subprocess
import sys
from typing import Any

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RANKS = os.path.join(HERE, "ddp_ranks.py")
_SPEC = importlib.util.spec_from_file_location("ddp_ranks", RANKS)
assert _SPEC is not None and _SPEC.loader is not None
ranks_module = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ranks_module)
kit = ranks_module.kit

STEPS = 3
RESUME_STEPS = 10


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def launch(scenario: str, out_dir: str, options: dict[str, Any], world_size: int | None,
           expect_failure: bool = False) -> list[dict[str, Any]] | str:
    """Run ``scenario`` at ``world_size`` gloo ranks (``None``: one plain process) and return each rank's result.

    With ``expect_failure`` the process (one plain process) must fail; its log is returned."""
    os.makedirs(out_dir, exist_ok=True)
    base = {key: value for key, value in os.environ.items()
            if key not in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")}
    port = _free_port()
    processes = []
    logs = []
    for rank in range(world_size or 1):
        env = dict(base)
        if world_size is not None:
            env.update(WORLD_SIZE=str(world_size), RANK=str(rank), LOCAL_RANK=str(rank),
                       MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
        log_path = os.path.join(out_dir, f"rank{rank}.log")
        logs.append(log_path)
        with open(log_path, "w") as log:
            processes.append(subprocess.Popen(
                [sys.executable, RANKS, scenario, out_dir, json.dumps(options)], env=env, stdout=log,
                stderr=subprocess.STDOUT))
    for process in processes:
        process.wait(timeout=900)
    texts = []
    for path in logs:
        with open(path) as handle:
            texts.append(handle.read())
    if expect_failure:
        assert processes[0].returncode != 0, texts[0][-3000:]
        return texts[0]
    for process, text in zip(processes, texts):
        assert process.returncode == 0, text[-6000:]
    return [torch.load(os.path.join(out_dir, f"rank{rank}.pt"), weights_only=False)
            for rank in range(world_size or 1)]


@pytest.fixture(scope="module")
def config_dir(tmp_path_factory: pytest.TempPathFactory) -> str:
    return kit.stream_config_dir(str(tmp_path_factory.mktemp("ddp_configs")))


def assert_ranks_identical(results: list[dict[str, Any]], key: str = "params") -> None:
    for result in results[1:]:
        for name, value in results[0][key].items():
            assert torch.equal(value, result[key][name]), f"ranks differ in {name}"


def assert_parameters_close(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> None:
    assert actual.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=1e-5, atol=1e-6, msg=name)


def flatten_state(state: Any, prefix: str = "") -> dict[str, Any]:
    """An optimizer state dict as one flat mapping from its nested keys to tensors and values."""
    if isinstance(state, dict):
        return {key: value for name, item in state.items() for key, value in flatten_state(item, f"{prefix}{name}/").items()}
    if isinstance(state, (list, tuple)):
        return {key: value for i, item in enumerate(state) for key, value in flatten_state(item, f"{prefix}{i}/").items()}
    return {prefix: state}


def assert_same_state(actual: Any, expected: Any) -> None:
    actual, expected = flatten_state(actual), flatten_state(expected)
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if torch.is_tensor(value):
            assert torch.equal(actual[key], value), key
        else:
            assert actual[key] == value, key


def gradient_mismatches(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> list[str]:
    """Names whose gradient misses the tolerance, or that one side lacks."""
    bad = sorted(set(actual) ^ set(expected))
    for name in sorted(set(actual) & set(expected)):
        scale = float(expected[name].abs().max())
        if not torch.allclose(actual[name], expected[name], rtol=1e-4, atol=1e-6 * scale):
            bad.append(name)
    return bad


class TestTrainStep:
    @pytest.fixture(scope="class")
    @classmethod
    def runs(cls, config_dir: str, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
        out = str(tmp_path_factory.mktemp("ddp_step"))
        options = {"config_dir": config_dir, "steps": STEPS}
        adamw = dict(options, optimizer="AdamW")
        return {
            "single": launch("step", os.path.join(out, "single"), options, None)[0],
            "ddp": launch("step", os.path.join(out, "ddp"), options, 2),
            "accumulated": launch("step", os.path.join(out, "acc"), dict(options, accumulation=2), None)[0],
            "per_rank_means": launch("step", os.path.join(out, "per_rank"), dict(options, per_rank_means=True), 2),
            "single_adamw": launch("step", os.path.join(out, "single_adamw"), adamw, None)[0],
            "ddp_adamw": launch("step", os.path.join(out, "ddp_adamw"), adamw, 2),
        }

    def test_the_shards_cover_the_cases_ddp_must_survive(self) -> None:
        batch = ranks_module.golden_batch()
        first = ranks_module.shard(list(range(kit.TRAIN_BATCH)), 0, 2)
        # Rank 0's share has no sequence with its conditioning dropped and no outlier: the null memory and the
        # outlier head still need a gradient on that rank.
        assert all(bool(batch["condition_mask"][row]) for row in first)
        assert all(int(torch.as_tensor(batch["outlier_mask"][row]).sum()) == 0 for row in first)
        assert not all(bool(value) for value in batch["condition_mask"])

    @pytest.mark.parametrize("run", ["ddp", "ddp_adamw"])
    def test_the_ranks_hold_the_same_parameters(self, runs: dict[str, Any], run: str) -> None:
        assert_ranks_identical(runs[run])

    def test_two_ranks_take_the_single_process_steps(self, runs: dict[str, Any]) -> None:
        assert_parameters_close(runs["ddp_adamw"][0]["params"], runs["single_adamw"]["params"])

    def test_every_gradient_matches_including_the_null_memory_and_the_outlier_head(self, runs: dict[str, Any]) -> None:
        single, ddp = runs["single"]["grads"], runs["ddp"][0]["grads"]
        assert "null_memory" in single and any(name.startswith("outlier_head.") for name in single)
        assert gradient_mismatches(ddp, single) == []
        for result in runs["ddp"][1:]:
            assert_ranks_identical([runs["ddp"][0], result], key="grads")

    def test_two_micro_batches_take_the_single_process_gradient(self, runs: dict[str, Any]) -> None:
        # One process at two micro-batches of 4 trains the same objective as one piece: the batch's mean.
        assert gradient_mismatches(runs["accumulated"]["grads"], runs["single"]["grads"]) == []

    def test_the_gradient_check_can_fail(self, runs: dict[str, Any]) -> None:
        # Per-rank means (each rank normalizes by its own shard's counts) weight the shards unequally: a different
        # objective, which the same tolerance must reject.
        assert gradient_mismatches(runs["per_rank_means"][0]["grads"], runs["single"]["grads"]) != []

    @pytest.mark.parametrize("run", ["", "_adamw"])
    def test_rank_zero_logs_the_global_values(self, runs: dict[str, Any], run: str) -> None:
        # Under AdaMuon only the first step is compared (its values come before any optimizer step).
        single, ddp = runs[f"single{run}"]["logged"], runs[f"ddp{run}"][0]["logged"]
        assert len(single) == len(ddp) == STEPS
        assert runs[f"ddp{run}"][1]["logged"] == []
        compared = list(zip(single, ddp)) if run else [(single[0], ddp[0])]
        for expected, actual in compared:
            assert expected.keys() == actual.keys()
            for key in ("ce", "loss", "grad_norm", "train_outlier_loss", "train_z_loss", "train_log_z"):
                assert actual[key] == pytest.approx(expected[key], rel=1e-5), key
        assert runs[f"ddp{run}"][0]["total_pflops"] == pytest.approx(runs[f"single{run}"]["total_pflops"], rel=1e-12)


def test_each_rank_draws_its_own_dropout_and_noise(config_dir: str, tmp_path: Any) -> None:
    # Every process is seeded alike first (as torch's fixed default seed of older releases, or a launch script that
    # seeds, does). Control: two such processes draw the same values (dropout masks and pre-encoder noise of a
    # training-mode forward), so the ranks would repeat each other's draws unless each one re-seeds.
    options = {"config_dir": config_dir, "seed": 0}
    first = launch("draws", str(tmp_path / "plain1"), options, None)[0]
    second = launch("draws", str(tmp_path / "plain2"), options, None)[0]
    assert torch.equal(first["draws"], second["draws"])
    assert torch.equal(first["logits"], second["logits"])
    ranks = launch("draws", str(tmp_path / "ddp"), options, 2)
    assert not torch.equal(ranks[0]["draws"], ranks[1]["draws"])
    assert not torch.allclose(ranks[0]["logits"], ranks[1]["logits"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_each_rank_draws_its_own_cuda_values(config_dir: str, tmp_path: Any) -> None:
    options = {"config_dir": config_dir, "seed": 0, "cuda": True}
    first = launch("draws", str(tmp_path / "plain1"), options, None)[0]
    second = launch("draws", str(tmp_path / "plain2"), options, None)[0]
    assert torch.equal(first["cuda_draws"], second["cuda_draws"])
    ranks = launch("draws", str(tmp_path / "ddp"), options, 2)
    assert not torch.equal(ranks[0]["cuda_draws"], ranks[1]["cuda_draws"])


class TestStreams:
    """Each rank's training and validation streams, drawn by the trainer as a run draws them (two workers per rank),
    until every worker has filled two batches. No two batches may share their skeletons or their support points,
    within a rank or across ranks."""

    OPTIONS = {"batch_size": 8, "val_batch_size": 4, "num_workers": 2}

    @pytest.fixture(scope="class")
    @classmethod
    def runs(cls, config_dir: str, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
        out = str(tmp_path_factory.mktemp("ddp_streams"))
        options = dict(cls.OPTIONS, config_dir=config_dir)
        return {"fresh": launch("streams", os.path.join(out, "fresh"), options, 2),
                "shared_seed": launch("streams", os.path.join(out, "shared"), dict(options, shared_seed=True), 2)}

    @staticmethod
    def by_worker(batches: list[Any]) -> dict[int, list[tuple[str, str]]]:
        """Each worker's batches, in the order it filled them."""
        grouped: dict[int, list[tuple[str, str]]] = {}
        for skeletons, points, worker in batches:
            grouped.setdefault(worker, []).append((skeletons, points))
        return grouped

    @staticmethod
    def repeats(batches: list[Any]) -> tuple[int, int]:
        """How many batches repeat an earlier one's skeletons, and how many its support points."""
        skeletons, points = [batch[0] for batch in batches], [batch[1] for batch in batches]
        return len(skeletons) - len(set(skeletons)), len(points) - len(set(points))

    @pytest.mark.parametrize("run", ["fresh", "shared_seed"])
    @pytest.mark.parametrize("split", ["train", "val"])
    def test_every_worker_of_every_rank_drew(self, runs: dict[str, Any], run: str, split: str) -> None:
        for rank in runs[run]:
            grouped = self.by_worker(rank[split])
            assert sorted(grouped) == [0, 1]
            assert all(len(batches) >= 2 for batches in grouped.values())

    @pytest.mark.parametrize("split", ["train", "val"])
    def test_no_batch_repeats_within_a_rank_or_across_ranks(self, runs: dict[str, Any], split: str) -> None:
        ranks = runs["fresh"]
        for rank in ranks:
            assert self.repeats(rank[split]) == (0, 0)
        assert self.repeats(ranks[0][split] + ranks[1][split]) == (0, 0)

    def test_no_two_batches_have_a_seed_in_common(self, runs: dict[str, Any]) -> None:
        # Training and validation, on both ranks. The ranks' own generators were in the same state at the start.
        seeds = [rank["seeds"] for rank in runs["fresh"]]
        assert all(len(rank) >= 8 and None not in rank for rank in seeds)
        assert len({*seeds[0], *seeds[1]}) == len(seeds[0]) + len(seeds[1])

    @pytest.mark.parametrize("split", ["train", "val"])
    def test_the_check_finds_streams_that_repeat_each_other(self, runs: dict[str, Any], split: str) -> None:
        # Every worker of every rank seeded (0, 0): each worker fills the same batches in the same order, so the
        # same check finds repeats within a rank and across ranks.
        firsts = [[batches[:2] for _, batches in sorted(self.by_worker(rank[split]).items())]
                  for rank in runs["shared_seed"]]
        assert all(sequence == firsts[0][0] for rank in firsts for sequence in rank)
        for rank in runs["shared_seed"]:
            assert self.repeats(rank[split]) != (0, 0)
        assert set(map(tuple, runs["shared_seed"][0][split])) & set(map(tuple, runs["shared_seed"][1][split]))


@pytest.mark.parametrize("world_size, stream", [(None, "training"), (2, "training"), (2, "validation")])
def test_a_run_that_loses_a_data_worker_takes_all_its_steps(config_dir: str, tmp_path: Any,
                                                            world_size: int | None, stream: str) -> None:
    """The last rank loses its only training or validation worker in the middle of a batch. It starts another, the
    other rank waits for it, and both take every step. The two streams' losses are logged apart."""
    steps, loses = 4, (world_size or 1) - 1
    options = {"config_dir": config_dir, "out_dir": str(tmp_path), "steps": steps, "loses": loses, "stream": stream,
               "deadline_s": 300}
    results = launch("lost_worker", str(tmp_path), options, world_size)
    assert [result["steps"] for result in results] == [list(range(steps))] * len(results)
    assert_ranks_identical(results)
    other = {"training": "validation", "validation": "training"}[stream]
    assert [result["deaths"] for result in results] == [
        {stream: int(rank == loses), other: 0} for rank in range(len(results))]
    # Rank 0 logs the sum over the ranks, at every step.
    assert [entry["step"] for entry in results[0]["logged"]] == list(range(steps))
    logged = {"training": "data/n_worker_deaths", "validation": "data/n_val_worker_deaths"}
    assert [entry[logged[stream]] for entry in results[0]["logged"]][-1] == 1
    assert [entry[logged[other]] for entry in results[0]["logged"]] == [0] * steps
    for rank, result in enumerate(results):
        with open(tmp_path / f"rank{rank}.log") as handle:
            log = handle.read()
        assert log.count("Deaths in this stream so far") == len(result["died"]) == int(rank == loses)
        for pid in result["died"]:
            assert f"Data worker 0 (pid {pid}) died: SIGKILL, killed from outside, possibly out of memory." in log


def test_newton_schulz_sharded_over_two_and_three_ranks(config_dir: str, tmp_path: Any) -> None:
    initial = {name: parameter.detach().clone() for name, parameter in kit.small_model().named_parameters()}
    single = launch("newton_schulz", str(tmp_path / "single"), {"config_dir": config_dir}, None)[0]["params"]
    for world_size in (2, 3):
        results = launch("newton_schulz", str(tmp_path / f"ns{world_size}"), {"config_dir": config_dir}, world_size)
        assert_ranks_identical(results)
        for name, value in results[0]["params"].items():
            update, expected = value - initial[name], single[name] - initial[name]
            limit = 2.0 ** -8 * float(expected.abs().max())
            assert float((update - expected).abs().max()) <= limit, (world_size, name)


def test_a_checkpoint_of_two_ranks_resumes_exactly_at_two_and_loads_the_same_state_at_one(
        config_dir: str, tmp_path: Any) -> None:
    checkpoints = str(tmp_path / "checkpoints")
    launch("save", str(tmp_path / "save"), {"config_dir": config_dir, "steps": STEPS,
                                            "checkpoint_directory": checkpoints}, 2)
    checkpoint = os.path.join(checkpoints, f"checkpoint_{STEPS}")
    assert os.path.isfile(os.path.join(checkpoint, "COMPLETE"))
    uninterrupted = launch("step", str(tmp_path / "whole"), {"config_dir": config_dir,
                                                             "steps": STEPS + RESUME_STEPS}, 2)[0]
    options = {"config_dir": config_dir, "checkpoint": checkpoint, "steps": RESUME_STEPS}
    at_one = launch("resume", str(tmp_path / "at1"), options, None)[0]
    at_two = launch("resume", str(tmp_path / "at2"), options, 2)
    assert at_one["first"] == STEPS and at_two[0]["first"] == STEPS
    assert_ranks_identical(at_two)
    for name, value in uninterrupted["params"].items():
        assert torch.equal(at_two[0]["params"][name], value), name
    for key in ("params", "optimizer"):
        assert_same_state(at_one["loaded"][key], at_two[0]["loaded"][key])


def test_a_resume_at_another_global_batch_is_refused(config_dir: str, tmp_path: Any) -> None:
    checkpoints = str(tmp_path / "checkpoints")
    launch("save", str(tmp_path / "save"), {"config_dir": config_dir, "steps": 1,
                                            "checkpoint_directory": checkpoints}, None)
    log = launch("resume", str(tmp_path / "other"), {"config_dir": config_dir, "steps": 1, "batch_size": 4,
                                                     "checkpoint": os.path.join(checkpoints, "checkpoint_1")},
                 None, expect_failure=True)
    assert isinstance(log, str) and "global batch of 8" in log


def test_sharded_validation_gives_the_single_process_numbers(config_dir: str, tmp_path: Any) -> None:
    options = {"config_dir": config_dir, "batch_size": 2}
    single = launch("validate", str(tmp_path / "single"), options, None)[0]["logged"]
    results = launch("validate", str(tmp_path / "ddp"), options, 2)
    ddp = results[0]["logged"]
    assert results[1]["logged"] == {}
    assert "val_outlier_auroc" in single and "val_z_loss" in single
    assert ddp.keys() == single.keys()
    for key, value in single.items():
        assert ddp[key] == pytest.approx(value, rel=1e-6), key


class TestRefusals:
    @pytest.fixture(scope="class")
    @classmethod
    def trainer(cls, config_dir: str) -> Any:
        from flash_ansr.train.distributed import DistContext
        trainer = ranks_module.make_trainer(config_dir)
        trainer.dist = DistContext(rank=0, world_size=2)
        yield trainer
        trainer._release_datasets()

    def test_a_global_batch_that_does_not_split_is_refused(self, trainer: Any) -> None:
        from flash_ansr.train.distributed import DistContext
        trainer.dist = DistContext(rank=0, world_size=3)
        try:
            with pytest.raises(ValueError, match="batch_size 8 is the global batch.*3 ranks"):
                trainer._check_data_parallel_settings()
        finally:
            trainer.dist = DistContext(rank=0, world_size=2)

    def test_gradient_accumulation_is_refused(self, trainer: Any) -> None:
        trainer.gradient_accumulation_steps = 2
        try:
            with pytest.raises(ValueError, match="gradient_accumulation_steps=2"):
                trainer._check_data_parallel_settings()
        finally:
            trainer.gradient_accumulation_steps = 1

    def test_a_length_split_is_refused(self, trainer: Any) -> None:
        trainer.length_split = (512, 2)
        try:
            with pytest.raises(ValueError, match="length_split"):
                trainer._check_data_parallel_settings()
        finally:
            trainer.length_split = None

    def test_a_finite_catalog_is_refused(self, trainer: Any) -> None:
        source = trainer.val_dataset.source
        mode = source.mode
        source.mode = "set"
        try:
            with pytest.raises(ValueError, match="val_dataset reads a finite catalog"):
                trainer._check_data_parallel_settings()
        finally:
            source.mode = mode

    def test_a_pre_compiled_dataset_is_refused(self, trainer: Any) -> None:
        trainer.val_dataset.data = [{}]
        try:
            with pytest.raises(ValueError, match="val_dataset is a pre-compiled dataset"):
                trainer._check_data_parallel_settings()
        finally:
            trainer.val_dataset.data = None

    def test_the_settings_of_the_recipe_pass(self, trainer: Any) -> None:
        trainer._check_data_parallel_settings()


class TestFixedValidation:
    """Validation on a fixed set (flash_ansr.data.fixed_set): each example's expression CE is recorded; a second pass
    of the same weights gives the same record bit for bit, ranks hold the same record, and two ranks of two workers
    match one process of one worker within the validation tolerance (1e-6 relative). The set carries the training
    stream's per-example draws (condition dropout, units, distractors), so both conditioning branches are in it."""

    SIZE = 22
    BATCH = 4

    @pytest.fixture(scope="class")
    @classmethod
    def runs(cls, config_dir: str, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
        import yaml

        from flash_ansr.data.fixed_set_build import build_fixed_set
        work = kit.stream_config_dir(str(tmp_path_factory.mktemp("fixed_val_set")))
        with open(os.path.join(work, "dataset_train.yaml")) as handle:
            train = yaml.safe_load(handle)
        with open(os.path.join(work, "dataset_val.yaml")) as handle:
            val = yaml.safe_load(handle)
        val.update({key: train[key] for key in ("condition_dropout", "units_block", "distractor_block")})
        recipe = os.path.join(work, "dataset_val_full.yaml")
        with open(recipe, "w") as handle:
            yaml.safe_dump(val, handle, sort_keys=False)
        max_seq_len = int(kit.small_model_config()["decoder_max_seq_len"])
        log = build_fixed_set(recipe, os.path.join(work, "val.npz"), size=cls.SIZE, seed=3, max_seq_len=max_seq_len,
                              batch_size=cls.BATCH, num_workers=2)
        served = os.path.join(work, "dataset_val_fixed.yaml")
        with open(served, "w") as handle:
            yaml.safe_dump(dict(val, fixed_set={"path": "./val.npz", "sha256": log["sha256"]}), handle, sort_keys=False)
        out = str(tmp_path_factory.mktemp("fixed_val"))
        options = {"config_dir": config_dir, "val_dataset": served, "batch_size": cls.BATCH}
        single_dir, ddp_dir = os.path.join(out, "single"), os.path.join(out, "ddp")
        return {"log": log,
                "single": launch("fixed_val", single_dir, dict(options, workers=1, out_dir=single_dir), None)[0],
                "ddp": launch("fixed_val", ddp_dir, dict(options, workers=2, out_dir=ddp_dir), 2),
                "dirs": {"single": single_dir, "ddp": ddp_dir}}

    @staticmethod
    def assert_records_equal(actual: dict[str, Any], expected: dict[str, Any]) -> None:
        import numpy as np
        assert actual.keys() == expected.keys()
        for key in expected:
            assert actual[key].dtype == expected[key].dtype and np.array_equal(actual[key], expected[key]), key

    def expected_batches(self, rank: int, world_size: int, workers: int) -> int:
        """Batches rank ``rank`` serves: each of its workers serves its share in batches of at most BATCH."""
        n = world_size * workers
        return sum(-(-len(range(rank * workers + w, self.SIZE, n)) // self.BATCH) for w in range(workers))

    def test_each_rank_serves_its_share_in_batches(self, runs: dict[str, Any]) -> None:
        assert runs["single"]["batches"] == [self.expected_batches(0, 1, 1)] * 2
        for rank, result in enumerate(runs["ddp"]):
            assert result["batches"] == [self.expected_batches(rank, 2, 2)] * 2

    def test_the_record_covers_the_file_and_both_branches(self, runs: dict[str, Any]) -> None:
        import numpy as np
        record = runs["single"]["records"][0]
        assert np.array_equal(record["index"], np.arange(self.SIZE))
        assert (record["expression_tokens"] > 0).all()
        assert record["conditioned"].any() and record["complexity_present"].any()

    def test_a_second_pass_is_bitwise_equal(self, runs: dict[str, Any]) -> None:
        for result in [runs["single"], *runs["ddp"]]:
            self.assert_records_equal(result["records"][1], result["records"][0])

    def test_the_ranks_hold_the_same_record(self, runs: dict[str, Any]) -> None:
        for result in runs["ddp"][1:]:
            for pass_index in range(2):
                self.assert_records_equal(result["records"][pass_index], runs["ddp"][0]["records"][pass_index])

    def test_two_ranks_of_two_workers_match_one_process(self, runs: dict[str, Any]) -> None:
        import numpy as np
        single, ddp = runs["single"]["records"][0], runs["ddp"][0]["records"][0]
        for key in ("index", "expression_tokens", "conditioned", "complexity_present"):
            assert np.array_equal(ddp[key], single[key]), key
        np.testing.assert_allclose(ddp["expression_ce_sum"], single["expression_ce_sum"], rtol=1e-6, atol=0)
        expected, actual = runs["single"]["logged"][0], runs["ddp"][0]["logged"][0]
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            assert actual[key] == pytest.approx(value, rel=1e-6), key
        assert runs["ddp"][1]["logged"] == []

    def test_the_record_holds_the_terms_of_the_logged_curves(self, runs: dict[str, Any]) -> None:
        record, logged = runs["single"]["records"][0], runs["single"]["logged"][0]
        ce, tokens, conditioned = record["expression_ce_sum"], record["expression_tokens"], record["conditioned"]
        assert ce.sum() / tokens.sum() == pytest.approx(logged["val_ce_expression"], rel=1e-6)
        assert ce[conditioned].sum() / tokens[conditioned].sum() == pytest.approx(
            logged["ce_split/val/expression/data_cond"], rel=1e-6)
        if (~conditioned).any():
            assert ce[~conditioned].sum() / tokens[~conditioned].sum() == pytest.approx(
                logged["ce_split/val/expression/data_uncond"], rel=1e-6)

    def test_rank_zero_writes_the_record(self, runs: dict[str, Any]) -> None:
        import numpy as np
        for name, result in (("single", runs["single"]), ("ddp", runs["ddp"][0])):
            with np.load(os.path.join(runs["dirs"][name], "val_per_example", "step_2.npz")) as data:
                assert str(data["fixed_set_sha256"]) == runs["log"]["sha256"]
                self.assert_records_equal({key: data[key] for key in result["records"][1]}, result["records"][1])
        assert not os.path.exists(os.path.join(runs["dirs"]["single"], "val_per_example", "step_1.npz"))


class TestFixedValidationUnevenRanks(TestFixedValidation):
    """Every test above with ranks that serve different batch counts: 17 entries over 2 ranks of 2 workers are
    shares of 5, 4, 4 and 4, so rank 0 serves 3 batches and rank 1 serves 2. The validation loop holds no collective
    per batch, so the pass completes and matches one process; a per-batch collective would hang here."""

    SIZE = 17

    def test_the_ranks_serve_different_batch_counts(self, runs: dict[str, Any]) -> None:
        assert [self.expected_batches(rank, 2, 2) for rank in range(2)] == [3, 2]
        assert [result["batches"][0] for result in runs["ddp"]] == [3, 2]
