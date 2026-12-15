"""A fixed set: each pass serves every entry once over all ranks and workers, with the same content for every split,
and it is refused when it is not the file, or not the recipe, its config names.

The set is built by ``build_fixed_set`` from the T8.3 validation recipe with the training stream's per-example draws
added (condition dropout, units, distractors), so every kind of per-example draw is exercised. 26 entries in
batches of 5 give shares that do not divide evenly: at (ranks, workers) = (2, 2) the shares hold 7, 7, 6 and 6
entries, each ending in a short batch.
"""
from __future__ import annotations

import collections
import hashlib
import importlib.util
import json
import os
from typing import Any

import numpy as np
import pytest
import yaml

from flash_ansr.data import FlashANSRDataset
from flash_ansr.data.fixed_set import FixedSet, FixedShare, file_sha256

HERE = os.path.dirname(os.path.abspath(__file__))
_SPEC = importlib.util.spec_from_file_location("make_golden_t83", os.path.join(HERE, "data", "make_golden_t83.py"))
assert _SPEC is not None and _SPEC.loader is not None
kit = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(kit)

SIZE = 26
BATCH = 5
SEED = 0
MAX_SEQ_LEN = int(kit.small_model_config()["decoder_max_seq_len"])
SPLITS = [(1, 1), (1, 4), (2, 2)]


def write_recipe(work: str) -> str:
    """The T8.3 validation recipe with the training stream's per-example draws (``dataset_val_full.yaml``)."""
    kit.stream_config_dir(work)
    with open(os.path.join(work, "dataset_train.yaml")) as handle:
        train = yaml.safe_load(handle)
    with open(os.path.join(work, "dataset_val.yaml")) as handle:
        val = yaml.safe_load(handle)
    for key in ("condition_dropout", "units_block", "distractor_block"):
        val[key] = train[key]
    path = os.path.join(work, "dataset_val_full.yaml")
    with open(path, "w") as handle:
        yaml.safe_dump(val, handle, sort_keys=False)
    return path


def serving_config(recipe: str, name: str, npz: str, sha256: str, **changes: Any) -> str:
    """``recipe`` with a ``fixed_set`` block (and ``changes``), written beside it as ``name``."""
    with open(recipe) as handle:
        config = yaml.safe_load(handle)
    config.update(changes)
    config["fixed_set"] = {"path": "./" + os.path.basename(npz), "sha256": sha256}
    path = os.path.join(os.path.dirname(recipe), name)
    with open(path, "w") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    return path


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    from flash_ansr.data.fixed_set_build import build_fixed_set

    work = str(tmp_path_factory.mktemp("fixed_set"))
    recipe = write_recipe(work)
    npz = os.path.join(work, "val.npz")
    log = build_fixed_set(recipe, npz, size=SIZE, seed=SEED, max_seq_len=MAX_SEQ_LEN, batch_size=BATCH,
                          num_workers=2)
    return {"work": work, "recipe": recipe, "npz": npz, "log": log,
            "config": serving_config(recipe, "dataset_val_fixed.yaml", npz, log["sha256"])}


def entry_digest(batch: dict[str, Any], row: int) -> str:
    digest = hashlib.sha256()
    for key in ("input_ids", "x_tensors", "y_tensors", "data_attn_mask", "err_tensors"):
        if key in batch:
            digest.update(batch[key][row].numpy().tobytes())
    condition = batch.get("condition_mask")
    digest.update(repr(None if condition is None else bool(condition[row])).encode())
    digest.update(repr(batch["complexity_variant"][row] if "complexity_variant" in batch else None).encode())
    return digest.hexdigest()


def serve(config: str, ranks: int, workers: int, passes: int = 1) -> list[list[dict[str, Any]]]:
    """Each rank's passes: per pass, each batch's file indices and its rows' digests."""
    out = []
    for rank in range(ranks):
        dataset = FlashANSRDataset.from_config(config)
        try:
            rank_passes = []
            for _ in range(passes):
                batches = []
                for batch in dataset.iterate(batch_size=BATCH, num_workers=workers, max_seq_len=MAX_SEQ_LEN,
                                             keep_alive=True, shard=(rank, ranks)):
                    indices = batch["index"].tolist()
                    assert len(indices) == batch["input_ids"].shape[0] <= BATCH
                    batches.append({"indices": indices,
                                    "digests": [entry_digest(batch, row) for row in range(len(indices))],
                                    "conditioned": [None if batch.get("condition_mask") is None
                                                    else bool(batch["condition_mask"][row])
                                                    for row in range(len(indices))],
                                    "complexity": list(batch.get("complexity_variant") or [None] * len(indices))})
                rank_passes.append(batches)
            out.append(rank_passes)
        finally:
            dataset.shutdown()
    return out


def union_faults(index_lists: list[list[int]], size: int) -> tuple[list[int], list[int]]:
    """The file entries a pass missed, and those it served more than once."""
    counts = collections.Counter(index for indices in index_lists for index in indices)
    return ([i for i in range(size) if counts[i] == 0], sorted(i for i, n in counts.items() if n > 1))


@pytest.fixture(scope="module")
def served(built: dict[str, Any]) -> dict[tuple[int, int], list[list[dict[str, Any]]]]:
    return {(ranks, workers): serve(built["config"], ranks, workers, passes=2) for ranks, workers in SPLITS}


@pytest.mark.parametrize("split", SPLITS)
def test_each_pass_serves_the_file_once(built: dict[str, Any], served: Any, split: tuple[int, int]) -> None:
    ranks, workers = split
    for pass_index in range(2):
        index_lists = [batch["indices"] for rank_passes in served[split] for batch in rank_passes[pass_index]]
        assert union_faults(index_lists, SIZE) == ([], [])
    dataset = FlashANSRDataset.from_config(built["config"])
    try:
        for rank in range(ranks):
            n_batches = dataset.fixed_set.n_batches(rank, ranks, workers, BATCH)
            assert len(served[split][rank][0]) == n_batches
    finally:
        dataset.shutdown()


def test_a_share_that_does_not_divide_ends_in_a_short_batch(served: Any) -> None:
    sizes = sorted(len(batch["indices"]) for rank_passes in served[(2, 2)] for batch in rank_passes[0])
    assert sizes == [1, 1, 2, 2, 5, 5, 5, 5]


def test_the_old_routing_repeats_entries(built: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    # Control: route as a stream over a finite catalog did, every worker enumerating the file from its first entry.
    # The same union check must find the repeats.
    def from_the_first_entry(self: FixedSet, rank: int, world_size: int, num_workers: int) -> list[FixedShare]:
        per_worker = -(-self.size // (world_size * num_workers))
        return [FixedShare(self.path, tuple(range(per_worker)), self.seed) for _ in range(num_workers)]

    monkeypatch.setattr(FixedSet, "shares", from_the_first_entry)
    monkeypatch.setattr(FixedSet, "n_batches", lambda self, rank, world, workers, batch: sum(
        -(-len(share.indices) // batch) for share in from_the_first_entry(self, rank, world, workers)))
    index_lists = [batch["indices"] for rank_passes in serve(built["config"], 2, 2) for batch in rank_passes[0]]
    missing, repeated = union_faults(index_lists, SIZE)
    assert repeated and missing


def test_every_split_and_pass_serves_the_same_content(served: Any) -> None:
    by_split = {}
    for split, rank_passes in served.items():
        for pass_index in range(2):
            digests = {index: digest for passes in rank_passes for batch in passes[pass_index]
                       for index, digest in zip(batch["indices"], batch["digests"])}
            by_split[(split, pass_index)] = digests
    reference = by_split[((1, 1), 0)]
    assert sorted(reference) == list(range(SIZE))
    for key, digests in by_split.items():
        assert digests == reference, key


def test_the_per_example_draws_vary_over_the_entries(served: Any) -> None:
    rows = [(conditioned, complexity) for passes in served[(1, 1)] for batch in passes[0]
            for conditioned, complexity in zip(batch["conditioned"], batch["complexity"])]
    assert {complexity is None for _, complexity in rows} == {True, False}
    assert all(conditioned is not None for conditioned, _ in rows)


def test_the_build_log_names_the_file_and_its_draws(built: dict[str, Any]) -> None:
    log = built["log"]
    assert log["sha256"] == file_sha256(built["npz"])
    assert log["size"] == SIZE and log["seed"] == SEED
    assert log["n_drawn"] == SIZE + len(log["drops"]["entries"])
    assert log["drops"]["by_reason"] == dict(collections.Counter(d["reason"] for d in log["drops"]["entries"]))
    assert log["catalog_files"] == []                        # the kit's holdout list is off
    assert {"symbolic-data", "flash-ansr", "simplipy", "numpy"} <= set(log["versions"])
    assert log["check"]["each_entry_once"] and log["check"]["identical_across_passes"]
    assert {entry["held"] for entry in log["transforms"]} == {"baked", "deterministic", "per-example", "off"}
    with open(os.path.splitext(built["npz"])[0] + ".build.json") as handle:
        assert json.load(handle)["sha256"] == log["sha256"]


def test_the_build_drops_by_name_what_the_stream_cannot_write(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from flash_ansr.data import streaming
    from flash_ansr.data.fixed_set_build import build_fixed_set
    from flash_ansr.utils.skeleton import NonFiniteExpressionError

    write_target = streaming.write_target
    calls = {"n": 0, "raised": 0}

    def every_third_is_not_finite(engine: Any, problem: Any, mode: Any) -> Any:
        calls["n"] += 1
        if calls["n"] % 3 == 0:
            calls["raised"] += 1
            raise NonFiniteExpressionError(list(problem.skeleton), "stand-in")
        return write_target(engine, problem, mode)

    # In the build's own filter only: the check passes run in worker processes with the real step, and must pass on
    # the entries the build kept.
    monkeypatch.setattr(streaming, "write_target", every_third_is_not_finite)
    recipe = write_recipe(str(tmp_path))
    log = build_fixed_set(recipe, str(tmp_path / "small.npz"), size=6, seed=1, max_seq_len=MAX_SEQ_LEN,
                          batch_size=4, num_workers=1)
    named = [d for d in log["drops"]["entries"] if d["reason"] == "nonfinite_tagged_form"]
    assert calls["raised"] >= 2
    assert sum("stand-in" in d["detail"] for d in named) == calls["raised"]
    assert all(d["skeleton"] and isinstance(d["draw"], int) for d in named)
    assert sorted({d["draw"] for d in log["drops"]["entries"]}) == sorted(d["draw"] for d in log["drops"]["entries"])
    assert log["drops"]["by_reason"]["nonfinite_tagged_form"] == len(named)
    assert log["n_drawn"] == 6 + len(log["drops"]["entries"])


def test_the_trainer_refuses_a_fixed_training_set_and_a_partial_validation() -> None:
    from types import SimpleNamespace

    from flash_ansr.train.train import Trainer

    fixed = SimpleNamespace(fixed_set=SimpleNamespace(size=SIZE))
    stream = SimpleNamespace(fixed_set=None)
    with pytest.raises(ValueError, match="train_dataset is a fixed set"):
        Trainer._check_fixed_sets(SimpleNamespace(train_dataset=fixed, val_dataset=stream), None)
    with pytest.raises(ValueError, match=f"val_size must be null or {SIZE}, not 100"):
        Trainer._check_fixed_sets(SimpleNamespace(train_dataset=stream, val_dataset=fixed), 100)
    for size in (None, SIZE):
        Trainer._check_fixed_sets(SimpleNamespace(train_dataset=stream, val_dataset=fixed), size)
    Trainer._check_fixed_sets(SimpleNamespace(train_dataset=stream, val_dataset=stream), 100)


class TestRefusals:
    def test_a_file_with_other_bytes(self, built: dict[str, Any]) -> None:
        config = serving_config(built["recipe"], "wrong_sha.yaml", built["npz"], "0" * 64)
        with pytest.raises(ValueError, match=f"has sha256 {built['log']['sha256']}, the config names 0000"):
            FlashANSRDataset.from_config(config)

    def test_another_recipe(self, built: dict[str, Any]) -> None:
        with open(built["recipe"]) as handle:
            complexity = yaml.safe_load(handle)["complexity_block"]
        config = serving_config(built["recipe"], "other_recipe.yaml", built["npz"], built["log"]["sha256"],
                                complexity_block=dict(complexity, p_present=0.5))
        with pytest.raises(ValueError, match="differs in complexity_block"):
            FlashANSRDataset.from_config(config)

    def test_a_file_without_a_record(self, built: dict[str, Any], tmp_path: Any) -> None:
        from symbolic_data import ProblemCatalog

        plain = str(tmp_path / "plain.npz")
        ProblemCatalog.from_problems(ProblemCatalog.from_npz(built["npz"]).problems[:3], name="plain").save(plain)
        with pytest.raises(ValueError, match="holds no fixed-set record"):
            FixedSet.open(plain, file_sha256(plain), {})

    @pytest.mark.parametrize("kwargs, message", [
        ({"size": SIZE - 1}, "served whole"), ({"steps": 3}, "served whole"), ({"size": SIZE, "seed": 1}, "seeds its own"),
        ({"n_per_equation": 2}, "n_per_equation must be 1"), ({"shard": (2, 2)}, "names no rank"),
    ])
    def test_iterating_it_as_a_stream(self, built: dict[str, Any], kwargs: dict[str, Any], message: str) -> None:
        dataset = FlashANSRDataset.from_config(built["config"])
        try:
            with pytest.raises(ValueError, match=message):
                next(dataset.iterate(batch_size=BATCH, num_workers=1, max_seq_len=MAX_SEQ_LEN, **kwargs))
        finally:
            dataset.shutdown()

    def test_its_length_is_the_file(self, built: dict[str, Any]) -> None:
        dataset = FlashANSRDataset.from_config(built["config"])
        try:
            assert len(dataset) == SIZE
        finally:
            dataset.shutdown()

    def test_a_finite_catalog_outside_a_fixed_set(self, built: dict[str, Any]) -> None:
        dataset = FlashANSRDataset.from_config(built["recipe"])
        dataset.source.mode = "set"
        try:
            with pytest.raises(ValueError, match="streams only as a fixed set"):
                next(dataset.iterate(steps=1, batch_size=BATCH, num_workers=1, max_seq_len=MAX_SEQ_LEN))
        finally:
            dataset.source.mode = "generate"
            dataset.shutdown()


def test_a_fixed_set_raises_on_an_overlong_entry_even_with_redraw(built: dict[str, Any]) -> None:
    """A fixed set serves every entry: ``overlong: redraw`` never skips one, and an entry over the length raises.
    (``overlong`` is part of the recipe a file was built from: the build's stream redraws too.)"""
    from flash_ansr.data.fixed_set_build import build_fixed_set

    with open(built["recipe"]) as handle:
        recipe = yaml.safe_load(handle)
    recipe["overlong"] = "redraw"
    # Beside the built recipe, so that its relative paths (catalog, tokenizer) and the file's resolve alike.
    redraw_recipe = os.path.join(built["work"], "dataset_val_redraw.yaml")
    with open(redraw_recipe, "w") as handle:
        yaml.safe_dump(recipe, handle, sort_keys=False)
    npz = os.path.join(built["work"], "val_redraw.npz")
    log = build_fixed_set(redraw_recipe, npz, size=SIZE, seed=SEED, max_seq_len=MAX_SEQ_LEN, batch_size=BATCH,
                          num_workers=1)
    config = serving_config(redraw_recipe, "dataset_val_fixed_redraw.yaml", npz, log["sha256"])
    dataset = FlashANSRDataset.from_config(config)
    try:
        assert dataset.overlong == "redraw"
        with pytest.raises(Exception, match="never truncates"):
            for _ in dataset.iterate(batch_size=BATCH, num_workers=1, max_seq_len=8):
                pass
    finally:
        dataset.shutdown()


def test_the_indices_read_only_their_entries(built: dict[str, Any]) -> None:
    from symbolic_data import ProblemCatalog

    from flash_ansr.data.fixed_set import load_share

    everything = ProblemCatalog.from_npz(built["npz"]).problems
    share = load_share(FixedShare(built["npz"], (3, 0, 17), SEED))
    assert list(share) == [3, 0, 17]
    for index, problem in share.items():
        assert np.array_equal(problem.x_support, everything[index].x_support)
        assert problem.skeleton == everything[index].skeleton
