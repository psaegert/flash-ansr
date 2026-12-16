"""Audit a training config's data stream before a run.

:func:`audit_stream` reads a training config (``train.yaml`` with the model and dataset files it names) and reports:

- **counts** over ``n_problems`` problems drawn as training draws them (the config's batch size and the model's
  ``decoder_max_seq_len``): the stream counters (:attr:`FlashANSRDataset.stream_counters`, e.g. ``n_overlong_redrawn``
  and the exact format's value counters), the batches a ``length_split`` block would take in pieces, and quantiles of
  the target lengths;
- **ground constants**: the problems drawn whose target holds ``np.pi`` or ``np.e`` (in the counts), and fixed
  expressions holding them written through the stream's own steps and encoded as candidates
  (:func:`ground_constant_cases`);
- **hashes** of the first batches of the seeded one-worker stream (sha256 of every collated tensor), which repeat on
  the same machine with the same packages and the same ``PYTHONHASHSEED``;
- **environment**: the Python and platform, ``PYTHONHASHSEED`` as set (``None`` means a random seed per process), and
  for each package its version, where pip recorded one, where it was installed from (a VCS commit, an archive URL
  with its hash, or a local directory), and the file its module was imported from. Version strings alone do not
  identify a pre-release build, and the installed metadata does not describe code imported from elsewhere (for
  example through ``PYTHONPATH``): compare the module file with the install.

A stream error (for example a value the tokenizer cannot write) ends the audit with that error, as it would end
training. The audit draws fresh entropy for the counts, so two count runs agree in distribution, not byte for byte;
only the hashes are reproducible.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
from importlib import metadata
from typing import Any

import numpy as np
import torch

from flash_ansr.data.data import FlashANSRDataset
from flash_ansr.utils.config_io import load_config

#: Packages whose versions and install sources the audit records: distribution name -> module name.
AUDIT_PACKAGES = {"flash-ansr": "flash_ansr", "symbolic-data": "symbolic_data", "simplipy": "simplipy",
                  "torch": "torch", "numpy": "numpy"}
#: Quantiles of the target lengths in the report.
LENGTH_QUANTILES = (0.5, 0.9, 0.99, 0.999, 1.0)
#: The ground constants a target keeps as symbols (flash_ansr.data.streaming.write_target).
GROUND_CONSTANTS = ("np.pi", "np.e")
#: Concrete expressions (prefix) holding the ground constants, for :func:`ground_constant_cases`: each is written in
#: the catalog's tagged canon, as the stream writes a target.
GROUND_CONSTANT_CASES: dict[str, list[str]] = {
    "pi*x1 + e*x2": ["+", "*", "np.pi", "x1", "*", "np.e", "x2"],
    "2*pi*x1": ["*", "2", "*", "np.pi", "x1"],
    "pi + 1.5*x1": ["+", "np.pi", "*", "1.5", "x1"],
    "pi*x1^2": ["*", "np.pi", "pow", "x1", "2"],
    "x1/(4*pi)": ["/", "x1", "*", "4", "np.pi"],
    "pi^2*x1": ["*", "pow", "np.pi", "2", "x1"],
    "x1/pi": ["/", "x1", "np.pi"],
    "sqrt(pi)*x1": ["*", "pow", "np.pi", "0.5", "x1"],
    "3/4*pi*x1": ["*", "0.75", "*", "np.pi", "x1"],
    "x1/(2*pi*x2)": ["/", "x1", "*", "2", "*", "np.pi", "x2"],
    "x1^2/(4*pi)": ["*", "0.25", "*", "pow", "np.pi", "-1", "pow", "x1", "2"],
    "e*x1 + 1.5": ["+", "*", "np.e", "x1", "1.5"],
}


def package_provenance(name: str, module: str | None = None) -> dict[str, Any]:
    """The installed version of distribution ``name``, its source where pip recorded it (``direct_url.json``,
    PEP 610), and the file ``module`` is imported from (``module_file``, ``None`` if it cannot be found)."""
    record: dict[str, Any] = {}
    if module is not None:
        spec = importlib.util.find_spec(module)
        record["module_file"] = spec.origin if spec is not None else None
    try:
        distribution = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return {"version": None, **record}
    record = {"version": distribution.version, **record}
    text = distribution.read_text("direct_url.json")
    if text:
        direct = json.loads(text)
        record["url"] = direct.get("url")
        if "vcs_info" in direct:
            record["vcs"] = direct["vcs_info"].get("vcs")
            record["commit"] = direct["vcs_info"].get("commit_id")
        if "archive_info" in direct:
            archive = direct["archive_info"]
            record["archive_hash"] = archive.get("hashes", {}).get("sha256") or archive.get("hash")
        if direct.get("dir_info", {}).get("editable"):
            record["editable"] = True
    return record


def environment() -> dict[str, Any]:
    """Python, platform, ``PYTHONHASHSEED`` (as set, ``None`` if unset) and the audited packages' provenance."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "executable": sys.executable,
        "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
        "packages": {name: package_provenance(name, module) for name, module in AUDIT_PACKAGES.items()},
    }


def read_training_config(train_config: str) -> dict[str, Any]:
    """The parts of a training config the stream depends on: the dataset file, the batch size, the decoder's length
    and the ``length_split`` block (validated as the trainer validates it)."""
    from flash_ansr.train.train import _length_split

    config = load_config(train_config)
    model = load_config(config["model"]) if isinstance(config["model"], str) else config["model"]
    if "decoder_max_seq_len" not in model:
        raise ValueError(f"{train_config}: the model config has no decoder_max_seq_len")
    if int(config.get("gradient_accumulation_steps", 1)) != 1 and config.get("length_split") is not None:
        raise ValueError(f"{train_config}: length_split needs gradient_accumulation_steps 1")
    return {
        "train_dataset": config["train_dataset"],
        "batch_size": int(config["batch_size"]),
        "max_seq_len": int(model["decoder_max_seq_len"]),
        "length_split": _length_split(config.get("length_split")),
    }


def _target_lengths(dataset: FlashANSRDataset, batch: dict[str, Any]) -> list[int]:
    """Target tokens per row of a raw batch (the non-padding tokens of ``input_ids``)."""
    pad = dataset.tokenizer["<pad>"]
    return [int(n) for n in (batch["input_ids"] != pad).sum(dim=1).tolist()]


def tensor_digest(batch: dict[str, Any]) -> str:
    """sha256 over every tensor of a collated batch, in key order: each key, dtype, shape and bytes."""
    digest = hashlib.sha256()
    for key in sorted(batch):
        values = batch[key] if isinstance(batch[key], (list, tuple)) else [batch[key]]
        for index, value in enumerate(values):
            if not isinstance(value, torch.Tensor):
                continue
            tensor = value.detach().cpu().contiguous()
            digest.update(f"{key}[{index}]|{tensor.dtype}|{tuple(tensor.shape)}|".encode())
            digest.update(tensor.numpy().tobytes() if tensor.dtype != torch.bfloat16 else
                          tensor.view(torch.int16).numpy().tobytes())
    return digest.hexdigest()


def batch_hashes(dataset: FlashANSRDataset, *, n_batches: int, batch_size: int, max_seq_len: int,
                 seed: int) -> list[str]:
    """Digests of the first ``n_batches`` collated batches of the seeded one-worker stream."""
    hashes = []
    for batch in dataset.iterate(steps=n_batches, batch_size=batch_size, num_workers=1, seed=seed,
                                 max_seq_len=max_seq_len):
        hashes.append(tensor_digest(dataset.collate(batch, device=torch.device("cpu"))))
    return hashes


def count_stream(dataset: FlashANSRDataset, *, n_problems: int, batch_size: int, max_seq_len: int,
                 length_split: tuple[int, int] | None, num_workers: int) -> dict[str, Any]:
    """Counts over ``ceil(n_problems / batch_size)`` training batches drawn with fresh entropy."""
    steps = math.ceil(n_problems / batch_size)
    lengths: list[int] = []
    n_batches = n_split = 0
    above = length_split[0] if length_split is not None else None
    constant_ids = {token: dataset.tokenizer[token] for token in GROUND_CONSTANTS if token in dataset.tokenizer}
    holding = dict.fromkeys([*constant_ids, "any"], 0)
    dataset.stream_counters.clear()
    for batch in dataset.iterate(steps=steps, batch_size=batch_size, num_workers=num_workers,
                                 max_seq_len=max_seq_len):
        n_batches += 1
        lengths.extend(_target_lengths(dataset, batch))
        if above is not None and dataset.token_bucket_length(batch) > above:
            n_split += 1
        if constant_ids:
            rows = [(batch["input_ids"] == index).any(dim=1) for index in constant_ids.values()]
            for token, row in zip(constant_ids, rows):
                holding[token] += int(row.sum())
            holding["any"] += int(torch.stack(rows).any(dim=0).sum())
    array = np.asarray(lengths)
    return {
        "n_problems": len(lengths),
        "n_batches": n_batches,
        "n_split_batches": n_split if above is not None else None,
        "target_length": {
            "max": int(array.max()) if len(array) else None,
            "quantiles": {str(q): float(np.quantile(array, q)) for q in LENGTH_QUANTILES} if len(array) else {},
            "n_above_split": int((array > above).sum()) if above is not None else None,
        },
        "stream_counters": dict(sorted(dataset.stream_counters.items())),
        # problems whose target holds each ground constant the vocabulary has, and either of them
        "n_problems_with_ground_constant": holding if constant_ids else None,
    }


def ground_constant_cases(dataset: FlashANSRDataset) -> list[dict[str, Any]]:
    """:data:`GROUND_CONSTANT_CASES` written as the stream writes a target and encoded as a candidate.

    The stream's steps: ``write_target`` in the catalog's target canon, ``target_numerals`` in the vocabulary's
    constants format, ``serialize_numeral_tokens``, the expression wrappers where the vocabulary has them, and the
    tokenizer with ``oov='raise'``. The candidate: :func:`flash_ansr.prior.encode_candidate` on the tagged target.
    Per case: ``target`` (the tagged canonical form), ``written`` (the stream wrote it), ``same_ids`` (the candidate's
    token ids equal the stream's) and ``error`` (the first error raised, else ``None``). A vocabulary without
    ``np.pi`` or ``np.e`` cannot write the cases holding it."""
    from flash_ansr.data.serialization import serialize_numeral_tokens
    from flash_ansr.data.streaming import _tagged_canonical_mode, target_numerals, write_target
    from flash_ansr.prior import encode_candidate
    from flash_ansr.utils import numerals

    catalog = dataset.source.catalog
    engine, tokenizer = catalog.simplipy_engine, dataset.tokenizer
    mode = _tagged_canonical_mode(catalog)
    constants_format = tokenizer.constants_format or numerals.CONSTANTS_FORMAT
    wrap = "<expression>" in tokenizer and "</expression>" in tokenizer
    cases = []
    for name, expression in GROUND_CONSTANT_CASES.items():
        case: dict[str, Any] = {"name": name, "target": None, "written": False, "same_ids": False, "error": None}
        try:
            problem = _ConcreteProblem(list(expression))
            _, target, skeleton, literals, site_numerals = write_target(engine, problem, mode)
            case["target"] = list(target)
            spelled = target_numerals(engine, target, site_numerals, literals, constants_format, mode)
            tokens, _numeric, _n_out = serialize_numeral_tokens(skeleton, spelled, constants_format)
            stream_ids = tokenizer.encode(["<expression>", *tokens, "</expression>"] if wrap else tokens, oov="raise")
            case["written"] = True
            encoded = encode_candidate(list(target), engine=engine, tokenizer=tokenizer, wrap=wrap)
            case["same_ids"] = encoded is not None and list(encoded[0]) == list(stream_ids)
        except Exception as error:  # noqa: BLE001 -- recorded per case; a start check reads it
            case["error"] = f"{type(error).__name__}: {error}"
        cases.append(case)
    return cases


class _ConcreteProblem:
    """A concrete expression as the stream receives a generative catalog's problem: literals in the tokens."""

    def __init__(self, skeleton: list[str]) -> None:
        self.skeleton = skeleton
        self.constants: list[float] = []


def audit_stream(train_config: str, *, n_problems: int, num_workers: int, seed: int = 0,
                 n_hash_batches: int = 4) -> dict[str, Any]:
    """Counts, first-batch hashes and environment of a training config's stream (see the module docstring)."""
    settings = read_training_config(train_config)
    record: dict[str, Any] = {
        "train_config": os.path.abspath(train_config),
        "settings": {key: (list(value) if isinstance(value, tuple) else value)
                     for key, value in settings.items()},
        "environment": environment(),
    }
    dataset = FlashANSRDataset.from_config(settings["train_dataset"])
    with dataset:
        record["hashes"] = {"seed": seed, "batch_size": settings["batch_size"],
                            "batches": batch_hashes(dataset, n_batches=n_hash_batches,
                                                    batch_size=settings["batch_size"],
                                                    max_seq_len=settings["max_seq_len"], seed=seed)}
        record["counts"] = count_stream(dataset, n_problems=n_problems, batch_size=settings["batch_size"],
                                        max_seq_len=settings["max_seq_len"],
                                        length_split=settings["length_split"], num_workers=num_workers)
        record["ground_constant_cases"] = ground_constant_cases(dataset)
    return record
