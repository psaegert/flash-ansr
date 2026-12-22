"""A fixed set: realized problems stored in one file, served whole on every pass, each entry exactly once.

The file is a frozen symbolic-data catalog (``.npz``) written by ``scripts/build_val_file.py``. Its catalog
metadata (``fixed_set``) records the file's size, the seed of its per-example draws and the dataset recipe it was
built from (:func:`dataset_recipe`). A dataset config serves it with a ``fixed_set: {path, sha256}`` block; the
loader refuses a file whose bytes differ from ``sha256`` and a config whose recipe differs from the recorded one,
naming what differs.

What is fixed. The symbolic-data realization is stored: skeleton, literals, support size, inputs, noise in y and x,
outliers, error bars, and the columns an observer sees. The stream worker's own draws (the stated complexity, the
condition flag, units augmentation, distractors, missing values) use a generator seeded from ``(seed, index)`` for
each entry, so they are the same on every pass, for every worker and rank that serves the entry, in any order. The
rest of the worker's path is deterministic; dropout and the pre-encoder noise are off in evaluation.

Sharding. With ``world_size`` ranks of ``num_workers`` workers each, worker ``w`` of rank ``r`` is global worker
``g = r * num_workers + w`` and serves the entries ``i`` with ``i % (world_size * num_workers) == g``, in file order,
in batches of at most ``batch_size``: every entry once per pass over all ranks and workers, a short last batch where
a share does not divide evenly.
"""
import hashlib
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import yaml

#: The catalog-metadata key a fixed set's record lives under.
FIXED_SET_META_KEY = "fixed_set"
#: The record's format; a file of another format is refused.
FIXED_SET_FORMAT = 1
#: Catalog keys that name another file, recorded by sha256 (their content can be restricted, e.g. a holdout list).
_FILE_SUFFIXES = (".yaml", ".yml", ".json", ".txt", ".npz", ".pkl")


def file_sha256(path: str) -> str:
    """The sha256 of a file's bytes, hex."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalized(value: Any) -> Any:
    """``value`` as JSON reads it back (tuples as lists, keys as strings), so a recipe compares equal to its record."""
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def _file_reference(value: Any, base: str) -> Any:
    """A string naming an existing file beside the catalog, as ``{file, sha256}``; anything else unchanged."""
    if isinstance(value, str) and value.endswith(_FILE_SUFFIXES):
        path = value if os.path.isabs(value) else os.path.join(base, value)
        if os.path.isfile(path):
            return {"file": os.path.basename(path), "sha256": file_sha256(path)}
    if isinstance(value, Mapping):
        return {key: _file_reference(item, base) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_file_reference(item, base) for item in value]
    return value


def _parsed(reference: Any) -> Any:
    """A config reference (a yaml path or an inline mapping) as its content, with the files it names by sha256."""
    if isinstance(reference, str) and reference.endswith((".yaml", ".yml")) and os.path.isfile(reference):
        with open(reference, encoding="utf-8") as handle:
            content = yaml.safe_load(handle)
        return _file_reference(content, os.path.dirname(os.path.abspath(reference)))
    if isinstance(reference, (str, Mapping, list, tuple, int, float, bool)) or reference is None:
        return reference
    raise ValueError(f"a fixed set records its dataset recipe as data; this config holds a {type(reference).__name__}")


def dataset_recipe(config: Mapping[str, Any]) -> dict[str, Any]:
    """A dataset config as a fixed set records it: the catalog and the tokenizer as their parsed content, the files
    the catalog names (a holdout list) by sha256, and without the ``fixed_set`` block itself and ``max_worker_deaths``,
    which decides how the stream runs and not what it draws. Paths in ``config`` must already be resolved (as
    :meth:`FlashANSRDataset.from_config` resolves them)."""
    recipe = {key: value for key, value in config.items() if key not in (FIXED_SET_META_KEY, "max_worker_deaths")}
    source = dict(recipe.get("source") or {})
    if "catalog" in source:
        source["catalog"] = _parsed(source["catalog"])
    recipe["source"] = source
    if "tokenizer" in recipe:
        recipe["tokenizer"] = _parsed(recipe["tokenizer"])
    return _normalized(recipe)


def recipe_differences(recorded: Mapping[str, Any], current: Mapping[str, Any]) -> list[str]:
    """The keys where two recipes differ (``source`` by its own keys), sorted."""
    names: list[str] = []
    for key in sorted(set(recorded) | set(current)):
        if key == "source" and isinstance(recorded.get(key), Mapping) and isinstance(current.get(key), Mapping):
            names += [f"source.{sub}" for sub in sorted(set(recorded[key]) | set(current[key]))
                      if recorded[key].get(sub) != current[key].get(sub)]
        elif recorded.get(key) != current.get(key):
            names.append(key)
    return names


@dataclass(frozen=True)
class FixedShare:
    """One worker's share of a fixed set: the file, the entries it serves (in file order) and the per-example seed."""
    path: str
    indices: tuple[int, ...]
    seed: int


@dataclass(frozen=True)
class FixedSet:
    """A fixed-set file, checked against its config (:meth:`open`), and its split over workers and ranks."""
    path: str
    sha256: str
    size: int
    seed: int

    @classmethod
    def open(cls, path: str, sha256: str, config: Mapping[str, Any]) -> "FixedSet":
        """The fixed set at ``path``, refused unless its bytes have ``sha256`` and it was built from ``config``'s
        recipe. Reads the file's metadata only, not its problems."""
        from symbolic_data import catalog_metadata

        if not isinstance(sha256, str) or len(sha256) != 64:
            raise ValueError(f"fixed_set.sha256 must be the file's sha256 (64 hex digits), got {sha256!r}")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"fixed_set.path {path!r} is not a file")
        actual = file_sha256(path)
        if actual != sha256.lower():
            raise ValueError(f"fixed_set: the file {path!r} has sha256 {actual}, the config names {sha256}; "
                             "copy the file the config was written for, never a rebuild")
        record = catalog_metadata(path).get(FIXED_SET_META_KEY)
        if not isinstance(record, Mapping) or record.get("format") != FIXED_SET_FORMAT:
            raise ValueError(f"fixed_set: {path!r} holds no fixed-set record of format {FIXED_SET_FORMAT}; "
                             "write fixed sets with scripts/build_val_file.py")
        differences = recipe_differences(record["recipe"], dataset_recipe(config))
        if differences:
            raise ValueError(f"fixed_set: {path!r} was built from another dataset recipe; it differs in "
                             f"{', '.join(differences)}. Serve it with the config it was built from, or build a new "
                             "file for this one")
        return cls(path=path, sha256=actual, size=int(record["size"]), seed=int(record["seed"]))

    def shares(self, rank: int, world_size: int, num_workers: int) -> list[FixedShare]:
        """The shares of rank ``rank``'s ``num_workers`` workers, worker by worker."""
        total = world_size * num_workers
        return [FixedShare(self.path, tuple(range(rank * num_workers + worker, self.size, total)), self.seed)
                for worker in range(num_workers)]

    def n_batches(self, rank: int, world_size: int, num_workers: int, batch_size: int) -> int:
        """How many batches rank ``rank`` yields in one pass."""
        return sum(math.ceil(len(share.indices) / batch_size) for share in self.shares(rank, world_size, num_workers))


def example_rng(seed: int, index: int) -> np.random.Generator:
    """The generator of the stream worker's own draws for fixed-set entry ``index``."""
    return np.random.default_rng([seed, index])


def load_share(share: FixedShare) -> dict[int, Any]:
    """The problems of a share, by file index; only these entries' arrays are read."""
    from symbolic_data import ProblemCatalog

    problems = ProblemCatalog.from_npz(share.path, indices=share.indices).problems or []
    return dict(zip(share.indices, problems))
