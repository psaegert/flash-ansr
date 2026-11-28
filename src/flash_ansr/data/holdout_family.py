"""The holdout family key a catalog config names must be the key the catalog was built with.

symbolic-data's generative catalogs take a ``holdout_family`` key (``legacy`` | ``precise``) that decides which
draws the benchmark holdout rejects, so it is baked into every training corpus. A symbolic-data that predates the
key reads only the keys it knows: it ignores ``holdout_family`` and always builds the legacy holdout. A config that
names ``precise`` would then train, sample a prior or verify a holdout under ``legacy`` without a word. Every place
flash-ansr builds a training or holdout catalog from a config therefore calls :func:`check_holdout_family` on the
built catalog:

- a config that names no key is not checked (it gets whatever the installed symbolic-data defaults to);
- a catalog without the attribute was built by a symbolic-data without the key, which is the legacy key;
- any other difference between the named and the built key raises :class:`HoldoutFamilyMismatchError`.
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

import yaml

from flash_ansr.utils.paths import substitute_root_path

#: The key a symbolic-data without ``holdout_family`` builds: it predates the key, and its holdout is the legacy one.
KEYLESS_HOLDOUT_FAMILY = "legacy"

#: The symbolic-data lines that carry the ``holdout_family`` key (the error message names them).
SYMBOLIC_DATA_WITH_THE_KEY = (
    "symbolic-data integration/0.19 with feat/holdout-precise-default (SimpliPy 0.14 line) or port/simplipy-0.15 "
    "with port/holdout-precise-default (SimpliPy 0.15 line), or a release that includes them")


class HoldoutFamilyMismatchError(RuntimeError):
    """The catalog config names a holdout family key the installed symbolic-data did not build."""


def named_holdout_family(spec: Any) -> str | None:
    """The ``holdout_family`` a catalog spec names, or ``None`` when it names none.

    ``spec`` is anything flash-ansr hands to symbolic-data as a catalog: an inline mapping, the path of a catalog
    yaml, a directory holding a saved catalog (its ``catalog.yaml``), or a ``name[@version]`` reference (read from the
    resolved artifact, which building the catalog has already fetched). A built catalog object names nothing, and
    neither does a reference that cannot be read here.
    """
    if isinstance(spec, Mapping):
        value = spec.get("holdout_family")
        return None if value is None else str(value)
    if not isinstance(spec, (str, os.PathLike)):
        return None
    path = substitute_root_path(str(spec))
    if os.path.isdir(path):
        path = os.path.join(path, "catalog.yaml")
    if not os.path.isfile(path):
        try:
            from symbolic_data.resolver import resolve
            path = resolve(str(spec)).path
        except Exception:  # noqa: BLE001 - an unreadable reference names nothing we can check
            return None
    if path.endswith(".npz"):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(config, Mapping):
        return None
    value = config.get("holdout_family")
    return None if value is None else str(value)


def built_holdout_family(catalog: Any) -> str:
    """The holdout family key ``catalog`` was built with; a catalog without the attribute is legacy."""
    return str(getattr(catalog, "holdout_family", KEYLESS_HOLDOUT_FAMILY))


def check_holdout_family(spec: Any, catalog: Any, *, where: str = "catalog") -> None:
    """Raise :class:`HoldoutFamilyMismatchError` when ``spec`` names a holdout family ``catalog`` was not built with."""
    error = holdout_family_error(spec, catalog, where=where)
    if error is not None:
        raise error


def holdout_family_error(spec: Any, catalog: Any, *, where: str = "catalog") -> HoldoutFamilyMismatchError | None:
    """The :class:`HoldoutFamilyMismatchError` for ``spec`` and ``catalog``, or ``None`` when they agree.

    For a caller that must raise later than it checks (a streaming worker raises once it holds a slot).

    Parameters
    ----------
    spec : Any
        The catalog spec the catalog was built from (see :func:`named_holdout_family`).
    catalog : Any
        The built catalog.
    where : str
        What the catalog is for, for the message (e.g. "dataset", "prior_sampling").
    """
    named = named_holdout_family(spec)
    if named is None:
        return None
    built = built_holdout_family(catalog)
    if named == built:
        return None
    try:
        import symbolic_data
        from importlib.metadata import version
        installed = f"symbolic-data {version('symbolic-data')} ({os.path.dirname(symbolic_data.__file__)})"
    except Exception:  # noqa: BLE001 - the version is decoration for the message
        installed = "the installed symbolic-data"
    keyless = not hasattr(catalog, "holdout_family")
    reason = (f"{installed} has no holdout_family key: it ignores the config's value and builds the legacy holdout"
              if keyless else f"{installed} built the catalog with holdout_family {built!r}")
    return HoldoutFamilyMismatchError(
        f"The {where} catalog config names holdout_family: {named!r}, but {reason}. The key decides which draws the "
        "benchmark holdout rejects, so the catalog would apply a different holdout than its config states. Install a "
        f"symbolic-data that knows the key ({SYMBOLIC_DATA_WITH_THE_KEY}). To reproduce a catalog built before the key "
        "existed, name holdout_family: legacy instead.")
