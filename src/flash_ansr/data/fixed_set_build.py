"""Build a fixed set (flash_ansr.data.fixed_set) from a dataset recipe: draw it once, drop by name what the stream
cannot serve, write the file with its record, check it, and return the build log.

The build draws from the recipe's source with ``numpy.random.default_rng(seed)`` and keeps the first ``size`` draws
the stream can serve. A draw is dropped, with its draw number, skeleton and reason, when the source could not realize
it (a placeholder: ``max_trials_exhausted`` or ``entry_error``) or when its tagged canonical form is not finite
(``nonfinite_tagged_form``), the same check the stream worker makes (:func:`flash_ansr.data.streaming.write_target`).
The domain rule of the recipe is unchanged; its rejections are the placeholders.

Under ``overlong: redraw_formula`` the build decides by length as training does. The catalog redraws the formulas that
cannot fit ``max_seq_len``, and the log counts them (``formulas_redrawn_for_length``). A formula it keeps can still be
too long in the units drawn for it. So the build draws the units of the entry each draw would become, from the
generator the stream uses for that entry (:func:`flash_ansr.data.fixed_set.example_rng`), and drops a draw whose
sequence is then over ``max_seq_len`` (``longer_than_max_seq_len``); the next draw is tried for the same entry.

The check serves the written file through the stream twice with ``num_workers`` workers and once with one worker: each
pass must serve every entry exactly once, and every entry's tokens and data must be byte-identical across the three
passes. An entry the stream would drop, or a sequence longer than ``max_seq_len`` (under ``overlong: raise`` and
``redraw``, where the build tests no length), fails the build.

The file is built once and copied: its sha256 covers the zip container, whose member timestamps differ between
builds. ``content_sha256`` covers the stored arrays and records alone, for comparing a rebuild with the original.
"""
import collections
import datetime
import hashlib
import json
import os
import platform
import zipfile
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Mapping

import numpy as np

from flash_ansr.data.fixed_set import (FIXED_SET_FORMAT, FIXED_SET_META_KEY, FixedSet, dataset_recipe,
                                       example_rng, file_sha256)

#: Each random or derived step on the path from a recipe to a validation batch, and how a fixed set holds it.
#: ``baked``: stored in the file at build. ``per-example``: drawn by the stream worker from the generator seeded
#: ``(seed, index)``, so the same for every pass, worker and rank. ``deterministic``: a function of the stored problem
#: and the config. ``off``: not applied in evaluation.
FIXED_SET_TRANSFORMS: tuple[tuple[str, str], ...] = (
    ("skeleton, literal values and variables (the catalog draw)", "baked"),
    ("support size and input points", "baked"),
    ("domain rejection (whole-box rule) and its retries", "baked"),
    ("noise in y: structure, shape, level", "baked"),
    ("errors in x on the visible inputs", "baked"),
    ("outliers and their mask", "baked"),
    ("error-bar style and bars", "baked"),
    ("observed columns", "baked"),
    ("tagged canonical form, literal masking, numeral spelling", "deterministic"),
    ("encoder view of unused columns, padding", "deterministic"),
    ("condition flag (condition_dropout)", "per-example"),
    ("stated complexity: present or not, form, spread or bounds values, block order", "per-example"),
    ("change of units (units_block)", "per-example"),
    ("distractor columns (distractor_block)", "per-example"),
    ("missing values (missing_values)", "per-example"),
    ("dropout, pre-encoder noise", "off"),
)


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def npz_content_sha256(path: str) -> str:
    """A sha256 over an npz's members (names, dtypes, shapes, bytes), independent of the zip container."""
    digest = hashlib.sha256()
    with zipfile.ZipFile(path) as archive:
        names = sorted(archive.namelist())
    with np.load(path, allow_pickle=False) as data:
        for member in names:
            key = member[:-4] if member.endswith(".npy") else member
            array = np.ascontiguousarray(data[key])
            digest.update(f"{key}|{array.dtype.str}|{array.shape}|".encode())
            digest.update(array.tobytes())
    return digest.hexdigest()


def _file_references(value: Any) -> list[dict[str, str]]:
    """Every ``{file, sha256}`` a recipe records (the files its catalog names, e.g. a holdout list)."""
    if isinstance(value, Mapping):
        if set(value) == {"file", "sha256"}:
            return [dict(value)]
        return [ref for item in value.values() for ref in _file_references(item)]
    if isinstance(value, list):
        return [ref for item in value for ref in _file_references(item)]
    return []


def _resolved_recipe_config(config: str | Mapping[str, Any]) -> dict[str, Any]:
    """The dataset config as ``FlashANSRDataset.from_config`` reads it (paths resolved), without a fixed_set block."""
    from flash_ansr.utils.config_io import load_config

    config_ = dict(load_config(config if isinstance(config, str) else dict(config)))
    if "dataset" in config_:
        config_ = dict(config_["dataset"])
    config_.pop(FIXED_SET_META_KEY, None)
    return config_


def _serve(path: str, sha256: str, config_: dict[str, Any], *, batch_size: int, num_workers: int,
           max_seq_len: int) -> dict[int, str]:
    """One pass of the fixed set at ``path``: each served entry's digest (tokens, data, bars, condition flag)."""
    from flash_ansr.data import FlashANSRDataset

    dataset = FlashANSRDataset.from_config({**config_, FIXED_SET_META_KEY: {"path": path, "sha256": sha256}})
    digests: dict[int, str] = {}
    try:
        for batch in dataset.iterate(batch_size=batch_size, num_workers=num_workers, max_seq_len=max_seq_len):
            condition = batch.get("condition_mask")
            for row, index in enumerate(batch["index"].tolist()):
                digest = hashlib.sha256()
                for key in ("input_ids", "x_tensors", "y_tensors", "data_attn_mask", "err_tensors"):
                    if key in batch:
                        digest.update(key.encode())
                        digest.update(batch[key][row].numpy().tobytes())
                if condition is not None:
                    digest.update(bytes([bool(condition[row])]))
                if index in digests:
                    raise RuntimeError(f"fixed-set entry {index} was served twice in one pass")
                digests[index] = digest.hexdigest()
    finally:
        dataset.shutdown()
    return digests


def _served_length(problem: Any, written: tuple[Any, ...], length_test: Any, catalog: Any,
                   units_block: dict[str, Any] | None, rng: np.random.Generator) -> int:
    """The tokens the stream writes for ``problem`` as a fixed-set entry whose own draws come from ``rng``: ``written``
    (:func:`~flash_ansr.data.streaming.write_target`'s answer) with its numbers in the units drawn first there."""
    from flash_ansr.data.streaming import target_numerals, units_holdout_check
    from flash_ansr.data.units import apply_units

    _, target, skeleton, values, site_numerals = written
    literals = np.asarray(values, dtype=np.float64)
    if units_block is not None:
        literals = apply_units(
            engine=length_test.engine, target_tokens=target, literals=literals, x_support=problem.x_support,
            y_support=problem.y_support, y_encoder=problem.y_support_noisy, variables=catalog.variables, rng=rng,
            cfg=units_block, is_held_out=units_holdout_check(catalog)).literals
    return length_test.written_length(skeleton, target_numerals(
        length_test.engine, target, site_numerals, literals, length_test.constants_format, length_test.mode))


def build_fixed_set(config: str | Mapping[str, Any], output: str, *, size: int, seed: int, max_seq_len: int,
                    batch_size: int = 64, num_workers: int = 4, max_draws: int | None = None) -> dict[str, Any]:
    """Draw, filter, write and check a fixed set of ``size`` entries from the dataset recipe ``config``; write it to
    ``output`` (``.npz``) and its build log beside it (``<output stem>.build.json``). Returns the log."""
    from symbolic_data import ProblemCatalog, ProblemSource

    from flash_ansr.data import FlashANSRDataset
    from flash_ansr.data.streaming import LengthTest, _tagged_canonical_mode, write_target
    from flash_ansr.utils.skeleton import NonFiniteExpressionError

    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")
    if not output.endswith(".npz"):
        raise ValueError(f"a fixed set is an .npz file, got {output!r}")
    config_ = _resolved_recipe_config(config)
    recipe = dataset_recipe(config_)
    # The recipe as the stream builds it: refusals by name, holdout-family check.
    stream = FlashANSRDataset.from_config(config_)
    source = ProblemSource(stream.source.config, rng=np.random.default_rng(seed))
    engine = source.catalog.simplipy_engine
    mode = _tagged_canonical_mode(source.catalog)
    length_test: LengthTest | None = None
    if stream.overlong == "redraw_formula":     # the formulas the stream's own catalog would keep
        length_test = LengthTest(source.catalog, stream.tokenizer, max_seq_len, units=stream.units_block is not None)
        source.catalog.length_test = length_test

    kept: list[Any] = []
    drops: list[dict[str, Any]] = []
    n_drawn = 0
    for problem in source:
        if len(kept) == size:
            break
        if max_draws is not None and n_drawn >= max_draws:
            raise RuntimeError(f"{max_draws} draws gave {len(kept)} of {size} entries ({len(drops)} dropped)")
        draw = n_drawn
        n_drawn += 1
        skeleton = None if problem.skeleton is None else [str(token) for token in problem.skeleton]
        if problem.is_placeholder:
            reason = ("max_trials_exhausted" if problem.placeholder_reason == "max_trials_exhausted"
                      else "entry_error")
            drops.append({"draw": draw, "reason": reason, "detail": problem.placeholder_reason,
                          "skeleton": skeleton, "eq_id": problem.eq_id})
            continue
        try:
            written = write_target(engine, problem, mode)
        except NonFiniteExpressionError as exc:
            drops.append({"draw": draw, "reason": "nonfinite_tagged_form", "detail": str(exc),
                          "skeleton": skeleton, "eq_id": problem.eq_id})
            continue
        if length_test is not None:
            length = _served_length(problem, written, length_test, source.catalog, stream.units_block,
                                    rng=example_rng(seed, len(kept)))
            if length > max_seq_len:
                drops.append({"draw": draw, "reason": "longer_than_max_seq_len", "detail": f"{length} tokens",
                              "skeleton": skeleton, "eq_id": problem.eq_id})
                continue
        kept.append(problem)
    if len(kept) < size:
        raise RuntimeError(f"the source ended after {n_drawn} draws with {len(kept)} of {size} entries")

    record = {"format": FIXED_SET_FORMAT, "size": size, "seed": int(seed), "recipe": recipe}
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    path = str(ProblemCatalog.from_problems(
        kept, name=os.path.splitext(os.path.basename(output))[0], meta={FIXED_SET_META_KEY: record}).save(output))
    sha256 = file_sha256(path)
    FixedSet.open(path, sha256, config_)        # the record reads back and matches the recipe

    passes = [_serve(path, sha256, config_, batch_size=batch_size, num_workers=num_workers, max_seq_len=max_seq_len)
              for _ in range(2)]
    passes.append(_serve(path, sha256, config_, batch_size=batch_size, num_workers=1, max_seq_len=max_seq_len))
    for k, digests in enumerate(passes):
        if sorted(digests) != list(range(size)):
            raise RuntimeError(f"check pass {k} served {len(digests)} of {size} entries")
    differing = [index for index in range(size) if len({digests[index] for digests in passes}) > 1]
    if differing:
        raise RuntimeError(f"{len(differing)} entries differ between passes or worker counts, first {differing[:5]}")

    log = {
        "file": os.path.basename(path),
        "sha256": sha256,
        "content_sha256": npz_content_sha256(path),
        "size": size,
        "seed": int(seed),
        "n_drawn": n_drawn,
        **({} if stream.overlong != "redraw_formula" else
           {"formulas_redrawn_for_length": dict(sorted(source.catalog.length_redrawn.items()))}),
        "drops": {"by_reason": dict(sorted(collections.Counter(d["reason"] for d in drops).items())),
                  "entries": drops},
        "recipe_sha256": hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest(),
        "catalog_sha256": hashlib.sha256(
            json.dumps(recipe["source"].get("catalog"), sort_keys=True).encode()).hexdigest(),
        "catalog_files": _file_references(recipe["source"].get("catalog")),
        "versions": {"symbolic-data": _package_version("symbolic-data"), "flash-ansr": _package_version("flash-ansr"),
                     "simplipy": _package_version("simplipy"), "numpy": np.__version__,
                     "python": platform.python_version()},
        "check": {"max_seq_len": max_seq_len, "batch_size": batch_size, "worker_counts": [num_workers, num_workers, 1],
                  "each_entry_once": True, "identical_across_passes": True},
        "transforms": [{"step": step, "held": held} for step, held in FIXED_SET_TRANSFORMS],
        "built_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    with open(os.path.splitext(path)[0] + ".build.json", "w", encoding="utf-8") as handle:
        json.dump(log, handle, indent=1)
        handle.write("\n")
    return log
