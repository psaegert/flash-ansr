"""The holdout family guard: the ``holdout_family`` a catalog config names must be the key symbolic-data built.

A symbolic-data that predates the key ignores it and builds the legacy holdout, so a config that names ``precise``
would silently train, sample a prior or verify a holdout under ``legacy``. The expected outcome, by config and
symbolic-data:

| config  | symbolic-data without the key | symbolic-data with the key |
|---------|-------------------------------|----------------------------|
| legacy  | passes                        | passes                     |
| precise | raises                        | passes                     |
| no key  | not checked                   | not checked                |

The suite runs under whichever symbolic-data is installed ("installed" rows follow the right column when it has the
key, the left one otherwise). The keyless column is also covered under a symbolic-data that has the key: the "keyless"
mode builds the REAL catalog class and removes the attribute, which is exactly the class a keyless symbolic-data
builds (the key is the only difference).
"""
import pytest
import yaml
from simplipy import SimpliPyEngine

import flash_ansr.prior as prior_module
import symbolic_data.source as source_module
from flash_ansr import Tokenizer
from flash_ansr.data import FlashANSRDataset
from flash_ansr.data.holdout_family import (
    KEYLESS_HOLDOUT_FAMILY, HoldoutFamilyMismatchError, built_holdout_family, check_holdout_family,
    holdout_family_error, named_holdout_family)
from flash_ansr.prior import PriorSampler
from flash_ansr.utils.paths import get_path
from symbolic_data.generative import LampleChartonCatalog, build_catalog

NAMED = ["legacy", "precise", None]


def _catalog_config(holdout_family: str | None) -> dict:
    """A small generative catalog over three variables (no pools: the key decides only what pools would register)."""
    config = {
        "type": "lample_charton",
        "simplipy_engine": "base",
        "holdout_pools": [],
        "sample_strategy": {
            "n_operator_distribution": "length_proportional",
            "min_operators": 1, "max_operators": 5, "power": 1,
            "max_length": 21, "max_tries": 4, "independent_dimensions": True,
        },
        "allow_nan": False,
        "simplify": True,
        "literal_prior": {"name": "normal", "kwargs": {"loc": 0, "scale": 5}},
        "support_sampler": {
            "support_prior": {"name": "uniform", "kwargs": {"low": -5, "high": 5, "min_value": -5, "max_value": 5}},
            "n_support_prior": {"name": "uniform", "kwargs": {"low": 4, "high": 16, "min_value": 4, "max_value": 16}},
        },
        "variables": ["x1", "x2", "x3"],
        "operator_weights": {"+": 10, "-": 10, "*": 10, "sin": 2, "pow": 2},
    }
    if holdout_family is not None:
        config["holdout_family"] = holdout_family
    return config


def _strip_key(catalog):
    """The catalog a symbolic-data without the key builds: the same class without the attribute."""
    catalog.__dict__.pop("holdout_family", None)
    return catalog


@pytest.fixture(scope="module")
def installed_has_key() -> bool:
    return hasattr(build_catalog(_catalog_config(None)), "holdout_family")


def _expect_raise(named: str | None, mode: str, installed_has_key: bool) -> bool:
    keyless = mode == "keyless" or not installed_has_key
    return named == "precise" and keyless


# --- reading the named key ---------------------------------------------------------------------------------------

def test_named_key_from_every_spec_form(tmp_path):
    config = _catalog_config("precise")
    assert named_holdout_family(config) == "precise"
    assert named_holdout_family(_catalog_config(None)) is None
    path = tmp_path / "catalog_train.yaml"
    path.write_text(yaml.safe_dump(_catalog_config("legacy")))
    assert named_holdout_family(str(path)) == "legacy"
    saved = tmp_path / "saved"
    saved.mkdir()
    (saved / "catalog.yaml").write_text(yaml.safe_dump(config))
    assert named_holdout_family(str(saved)) == "precise"            # a saved catalog directory
    assert named_holdout_family(build_catalog(_catalog_config(None))) is None   # a built catalog names nothing
    assert named_holdout_family(str(tmp_path / "missing.yaml")) is None


def test_a_catalog_without_the_attribute_is_legacy():
    catalog = _strip_key(build_catalog(_catalog_config(None)))
    assert not hasattr(catalog, "holdout_family")
    assert built_holdout_family(catalog) == KEYLESS_HOLDOUT_FAMILY == "legacy"


# --- the table, on the real catalog class ------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["installed", "keyless"])
@pytest.mark.parametrize("named", NAMED)
def test_the_guard_table(named, mode, installed_has_key):
    config = _catalog_config(named)
    catalog = build_catalog(config)
    if mode == "keyless":
        _strip_key(catalog)
    if _expect_raise(named, mode, installed_has_key):
        with pytest.raises(HoldoutFamilyMismatchError, match="holdout_family: 'precise'") as info:
            check_holdout_family(config, catalog)
        message = str(info.value)
        assert "has no holdout_family key" in message
        assert "feat/holdout-precise-default" in message and "port/holdout-precise-default" in message
    else:
        check_holdout_family(config, catalog)


def test_a_key_the_catalog_was_not_built_with_raises_even_when_symbolic_data_knows_the_key():
    config = _catalog_config("precise")
    catalog = build_catalog(_catalog_config(None))
    catalog.holdout_family = "legacy"     # a symbolic-data that knows the key but built the other one
    with pytest.raises(HoldoutFamilyMismatchError, match="built the catalog with holdout_family 'legacy'"):
        check_holdout_family(config, catalog)


def test_the_streaming_worker_gets_the_error_to_raise_later():
    catalog = _strip_key(build_catalog(_catalog_config("precise")))
    error = holdout_family_error(_catalog_config("precise"), catalog, where="streaming worker")
    assert isinstance(error, HoldoutFamilyMismatchError) and "streaming worker" in str(error)
    assert holdout_family_error(_catalog_config("legacy"), catalog) is None
    assert holdout_family_error(_catalog_config(None), catalog) is None


# --- the call sites ----------------------------------------------------------------------------------------------

def _keyless_build(monkeypatch, module):
    real = build_catalog
    monkeypatch.setattr(module, "build_catalog", lambda spec: _strip_key(real(spec)))


@pytest.mark.parametrize("mode", ["installed", "keyless"])
@pytest.mark.parametrize("named", NAMED)
def test_the_dataset_is_guarded(named, mode, installed_has_key, tmp_path, monkeypatch):
    catalog_path = tmp_path / "catalog_train.yaml"
    with open(get_path("configs", "test", "catalog_train.yaml"), encoding="utf-8") as handle:
        catalog_config = yaml.safe_load(handle)
    if named is not None:
        catalog_config["holdout_family"] = named
    catalog_path.write_text(yaml.safe_dump(catalog_config))
    dataset_config = {
        "source": {"catalog": str(catalog_path), "sampling": {"n_support": "prior", "n_validation": 0, "noise": 0.0}},
        "tokenizer": get_path("configs", "test", "tokenizer.yaml"),
        "padding": "zero",
    }
    if mode == "keyless":
        _keyless_build(monkeypatch, source_module)
    if _expect_raise(named, mode, installed_has_key):
        with pytest.raises(HoldoutFamilyMismatchError, match="dataset catalog config"):
            FlashANSRDataset.from_config(dataset_config)
    else:
        with FlashANSRDataset.from_config(dataset_config) as dataset:
            assert built_holdout_family(dataset.source.catalog) in ("legacy", "precise")


@pytest.mark.parametrize("mode", ["installed", "keyless"])
@pytest.mark.parametrize("named", NAMED)
def test_prior_sampling_is_guarded(named, mode, installed_has_key, monkeypatch):
    engine = SimpliPyEngine.load("base")
    tokenizer = Tokenizer.from_config(get_path("configs", "test", "tokenizer.yaml"))
    if mode == "keyless":
        _keyless_build(monkeypatch, prior_module)
    config = _catalog_config(named)
    if _expect_raise(named, mode, installed_has_key):
        with pytest.raises(HoldoutFamilyMismatchError, match="prior_sampling catalog config"):
            PriorSampler(config, engine=engine, tokenizer=tokenizer)
    else:
        sampler = PriorSampler(config, engine=engine, tokenizer=tokenizer)
        assert isinstance(sampler.catalog, LampleChartonCatalog)
