"""The stream audit (flash_ansr.data.stream_audit): provenance, digests, the training settings it reads, the counts
on a stub stream, and one run on the T8.3 recipe stream."""
import importlib.util
import json
import os
from typing import Any

import pytest
import torch
import yaml

from flash_ansr.data import stream_audit as A
from flash_ansr.utils.paths import get_path

_spec = importlib.util.spec_from_file_location("make_golden_t83", get_path("tests", "data", "make_golden_t83.py"))
assert _spec is not None and _spec.loader is not None
kit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kit)


class _Distribution:
    def __init__(self, version: str, direct: dict[str, Any] | None) -> None:
        self.version = version
        self._direct = direct

    def read_text(self, name: str) -> str | None:
        assert name == "direct_url.json"
        return json.dumps(self._direct) if self._direct is not None else None


@pytest.mark.parametrize("direct, expected", [
    (None, {"version": "1.0"}),
    ({"url": "https://example.org/repo", "vcs_info": {"vcs": "git", "commit_id": "abc123"}},
     {"version": "1.0", "url": "https://example.org/repo", "vcs": "git", "commit": "abc123"}),
    ({"url": "file:///w/pkg-1.0-py3-none-any.whl", "archive_info": {"hashes": {"sha256": "f00d"}}},
     {"version": "1.0", "url": "file:///w/pkg-1.0-py3-none-any.whl", "archive_hash": "f00d"}),
    ({"url": "file:///w/pkg-1.0.tar.gz", "archive_info": {"hash": "sha256=beef"}},
     {"version": "1.0", "url": "file:///w/pkg-1.0.tar.gz", "archive_hash": "sha256=beef"}),
    ({"url": "file:///src/pkg", "dir_info": {"editable": True}},
     {"version": "1.0", "url": "file:///src/pkg", "editable": True}),
])
def test_the_install_source_is_read_where_pip_recorded_it(monkeypatch: Any, direct: Any, expected: Any) -> None:
    monkeypatch.setattr(A.metadata, "distribution", lambda name: _Distribution("1.0", direct))
    assert A.package_provenance("pkg") == expected


def test_a_missing_package_has_no_version() -> None:
    assert A.package_provenance("no-such-package-installed-here") == {"version": None}
    assert A.package_provenance("no-such-package-installed-here", "no_such_module_here") == \
        {"version": None, "module_file": None}


def test_the_imported_module_file_is_recorded() -> None:
    record = A.package_provenance("flash-ansr", "flash_ansr")
    assert record["module_file"] == A.__file__.replace(os.path.join("data", "stream_audit.py"), "__init__.py")


def test_the_hash_seed_is_recorded_as_set(monkeypatch: Any) -> None:
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    assert A.environment()["PYTHONHASHSEED"] == "0"
    monkeypatch.delenv("PYTHONHASHSEED")
    record = A.environment()
    assert record["PYTHONHASHSEED"] is None
    assert set(record["packages"]) == set(A.AUDIT_PACKAGES)
    assert record["packages"]["torch"]["version"] is not None


def test_the_digest_covers_keys_dtypes_shapes_and_bytes() -> None:
    batch = {"a": torch.arange(6, dtype=torch.int64).reshape(2, 3), "b": [torch.ones(2), torch.zeros(1)],
             "c": "not a tensor", "d": torch.ones(2, dtype=torch.bfloat16)}
    reference = A.tensor_digest(batch)
    assert A.tensor_digest(dict(reversed(list(batch.items())))) == reference
    assert A.tensor_digest({**batch, "c": "other text"}) == reference
    changed = batch["a"].clone()
    changed[1, 2] += 1
    assert A.tensor_digest({**batch, "a": changed}) != reference
    assert A.tensor_digest({**batch, "a": batch["a"].to(torch.int32)}) != reference
    assert A.tensor_digest({**batch, "a": batch["a"].reshape(3, 2)}) != reference
    assert A.tensor_digest({**batch, "b": [torch.ones(2), torch.zeros(2)]}) != reference
    assert A.tensor_digest({**batch, "d": torch.full((2,), 2.0, dtype=torch.bfloat16)}) != reference
    assert A.tensor_digest({**batch, "e": torch.zeros(1)}) != reference


def _config_dir(work: Any, train: dict[str, Any] | None = None, model: dict[str, Any] | None = None) -> str:
    """The T8.3 configs (holdout list off) with the given train.yaml and model.yaml keys set."""
    kit.stream_config_dir(str(work))
    for name, changes in (("train.yaml", train or {}), ("model.yaml", model or {})):
        path = os.path.join(str(work), name)
        with open(path) as handle:
            config = yaml.safe_load(handle)
        for key, value in changes.items():
            if value is None:
                config.pop(key, None)
            else:
                config[key] = value
        with open(path, "w") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
    return os.path.join(str(work), "train.yaml")


def test_the_training_settings_are_read_as_the_trainer_reads_them(tmp_path: Any) -> None:
    path = _config_dir(tmp_path, train={"batch_size": 8, "length_split": {"above_tokens": 16, "micro_batches": 2}},
                       model={"decoder_max_seq_len": 300})
    settings = A.read_training_config(path)
    assert settings["batch_size"] == 8 and settings["max_seq_len"] == 300 and settings["length_split"] == (16, 2)
    assert settings["train_dataset"] == os.path.join(str(tmp_path), "dataset_train.yaml")
    assert A.read_training_config(_config_dir(tmp_path, train={"length_split": None}))["length_split"] is None


@pytest.mark.parametrize("train, model, message", [
    ({"length_split": {"above_tokens": 16}}, {}, "length_split"),
    ({"length_split": {"above_tokens": 16, "micro_batches": 2}, "gradient_accumulation_steps": 2}, {},
     "gradient_accumulation_steps 1"),
    ({}, {"decoder_max_seq_len": None}, "decoder_max_seq_len"),
])
def test_unusable_training_settings_are_refused(tmp_path: Any, train: Any, model: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        A.read_training_config(_config_dir(tmp_path, train=train, model=model))


class _Stream:
    """A stub dataset: fixed raw batches, a bucket length per batch and counters added per batch."""

    def __init__(self, batches: list[tuple[list[int], int, dict[str, int]]]) -> None:
        self.tokenizer = {"<pad>": 0}
        self.stream_counters: dict[str, int] = {"stale": 99}
        self._batches = batches
        self._bucket: dict[int, int] = {}
        self.calls: list[dict[str, Any]] = []

    def iterate(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        for lengths, bucket, counters in self._batches[:kwargs["steps"]]:
            ids = torch.zeros(len(lengths), max(lengths) + 2, dtype=torch.long)
            for row, n in enumerate(lengths):
                ids[row, :n] = 5
            self._bucket[id(ids)] = bucket
            for key, value in counters.items():
                self.stream_counters[key] = self.stream_counters.get(key, 0) + value
            yield {"input_ids": ids}

    def token_bucket_length(self, batch: dict[str, Any]) -> int:
        return self._bucket[id(batch["input_ids"])]


def test_the_counts_add_rows_split_batches_lengths_and_counters() -> None:
    stream = _Stream([([3, 9], 16, {"n_overlong_redrawn": 1}), ([4, 4], 8, {}), ([20, 1], 32, {"n_overlong_redrawn": 2}),
                      ([2, 2], 4, {"n_overlong_redrawn": 5})])
    counts = A.count_stream(stream, n_problems=6, batch_size=2, max_seq_len=64,  # type: ignore[arg-type]
                            length_split=(8, 2), num_workers=3)
    assert stream.calls == [{"steps": 3, "batch_size": 2, "num_workers": 3, "max_seq_len": 64}]
    assert counts["n_problems"] == 6 and counts["n_batches"] == 3
    assert counts["n_split_batches"] == 2                      # buckets 16 and 32 are above 8; 8 is not
    assert counts["target_length"]["max"] == 20
    assert counts["target_length"]["n_above_split"] == 2       # the rows of 9 and 20 tokens
    assert counts["target_length"]["quantiles"]["1.0"] == 20.0
    assert counts["stream_counters"] == {"n_overlong_redrawn": 3}   # the stale count is cleared first
    unsplit = A.count_stream(_Stream([([3], 16, {})]), n_problems=1, batch_size=1,  # type: ignore[arg-type]
                             max_seq_len=64, length_split=None, num_workers=1)
    assert unsplit["n_split_batches"] is None and unsplit["target_length"]["n_above_split"] is None


class _RowStream(_Stream):
    """A stub dataset whose raw batches are given row by row (token ids), with np.pi and np.e in its vocabulary."""

    def __init__(self, batches: list[list[list[int]]], vocabulary: dict[str, int]) -> None:
        super().__init__([])
        self.tokenizer = vocabulary
        self._rows = batches

    def iterate(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        for rows in self._rows[:kwargs["steps"]]:
            ids = torch.zeros(len(rows), max(map(len, rows)), dtype=torch.long)
            for index, row in enumerate(rows):
                ids[index, :len(row)] = torch.tensor(row)
            self._bucket[id(ids)] = 0
            yield {"input_ids": ids}


def test_the_counts_add_the_problems_holding_a_ground_constant() -> None:
    vocabulary = {"<pad>": 0, "x1": 3, "np.pi": 7, "np.e": 8}
    batches = [[[3, 7], [3, 3]], [[7, 8, 3], [8]], [[3], [7, 7, 3]]]
    counts = A.count_stream(_RowStream(batches, vocabulary), n_problems=6, batch_size=2,  # type: ignore[arg-type]
                            max_seq_len=64, length_split=None, num_workers=1)
    # a row counts once per constant however often it holds it; "any" counts rows holding either
    assert counts["n_problems_with_ground_constant"] == {"np.pi": 3, "np.e": 2, "any": 4}
    only_pi = A.count_stream(_RowStream(batches, {"<pad>": 0, "x1": 3, "np.pi": 7}), n_problems=6,  # type: ignore[arg-type]
                             batch_size=2, max_seq_len=64, length_split=None, num_workers=1)
    assert only_pi["n_problems_with_ground_constant"] == {"np.pi": 3, "any": 3}
    none = A.count_stream(_Stream([([3], 16, {})]), n_problems=1, batch_size=1,  # type: ignore[arg-type]
                          max_seq_len=64, length_split=None, num_workers=1)
    assert none["n_problems_with_ground_constant"] is None          # a vocabulary with neither: not counted


def test_a_case_the_candidate_does_not_encode_as_the_stream_writes_is_recorded(tmp_path: Any, monkeypatch) -> None:
    from flash_ansr import prior
    from flash_ansr.data.data import FlashANSRDataset

    settings = A.read_training_config(_config_dir(tmp_path))
    dataset = FlashANSRDataset.from_config(settings["train_dataset"])
    monkeypatch.setattr(prior, "encode_candidate", lambda *args, **kwargs: None)
    cases = A.ground_constant_cases(dataset)
    assert len(cases) == len(A.GROUND_CONSTANT_CASES)
    assert all(case["written"] and not case["same_ids"] and case["error"] is None for case in cases)


def test_an_audit_of_the_t83_stream(tmp_path: Any) -> None:
    """Hashes repeat within a process; counts cover the requested problems and agree with the lengths they report."""
    path = _config_dir(tmp_path, train={"batch_size": 8, "length_split": {"above_tokens": 32, "micro_batches": 2}})
    first = A.audit_stream(path, n_problems=24, num_workers=1, seed=kit.STREAM_SEED, n_hash_batches=2)
    second = A.audit_stream(path, n_problems=8, num_workers=1, seed=kit.STREAM_SEED, n_hash_batches=2)
    assert len(first["hashes"]["batches"]) == 2 and first["hashes"] == second["hashes"]
    assert len(set(first["hashes"]["batches"])) == 2
    counts = first["counts"]
    assert counts["n_problems"] == 24 and counts["n_batches"] == 3
    assert counts["target_length"]["max"] <= first["settings"]["max_seq_len"]
    # A row above the threshold pads its batch above it, so it is split; a split batch need not have such a row
    # (the numeric channel and the prompt count too).
    assert (counts["target_length"]["n_above_split"] > 0) <= (counts["n_split_batches"] > 0)
    assert 0 <= counts["n_split_batches"] <= counts["n_batches"]
    assert first["settings"]["length_split"] == [32, 2]
    assert first["environment"]["PYTHONHASHSEED"] == os.environ.get("PYTHONHASHSEED")
    # every fixed expression with np.pi or np.e is written by the stream and encodes as a candidate with its ids
    cases = first["ground_constant_cases"]
    assert [case["name"] for case in cases] == list(A.GROUND_CONSTANT_CASES)
    assert all(case["written"] and case["same_ids"] and case["error"] is None for case in cases)
    assert all(any(tok in ("np.pi", "np.e") for tok in case["target"]) for case in cases)
    holding = counts["n_problems_with_ground_constant"]
    assert set(holding) == {"np.pi", "np.e", "any"}
    assert max(holding["np.pi"], holding["np.e"]) <= holding["any"] <= counts["n_problems"]
    json.dumps(first)
