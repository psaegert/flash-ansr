"""A model whose SimpliPy engine this simplipy refuses (0.20.2): the error keeps SimpliPy's reason and names the
install that loads the model with the engine it was trained with, instead of only SimpliPy's suggestion to load
another engine (which would give other answers)."""
import json

import pytest
import yaml
from simplipy.asset_manager import get_path as simplipy_asset_path
from simplipy.compat import IncompatibleArtifactError
from simplipy.io import load_config as load_engine_config

from flash_ansr import get_path
from flash_ansr.model.flash_ansr_model import LEGACY_ENGINE_INSTALL, FlashANSRModel
from flash_ansr.utils.config_io import load_config


def _model_config(engine: str) -> dict:
    config = load_config(get_path("configs", "test", "model.yaml"))
    config["simplipy_engine"] = engine
    return config


def _refusal(engine: str) -> IncompatibleArtifactError:
    with pytest.raises(IncompatibleArtifactError) as info:
        FlashANSRModel.from_config(_model_config(engine))
    return info.value


def test_the_install_is_the_one_that_loads_the_published_models() -> None:
    assert LEGACY_ENGINE_INSTALL == 'pip install "flash-ansr==0.19.1" "simplipy==0.14.8"'


def test_rules_mined_by_simplipy_0_14_name_the_install(tmp_path) -> None:  # type: ignore[no-untyped-def]
    # The published v25.0-T8 case: their engine's rules were mined by simplipy 0.14.0, and SimpliPy 0.15 refuses
    # rule files mined before it, by the version their provenance sidecar records.
    config = load_engine_config(simplipy_asset_path("acj-4-llm_0.15", install=True))
    config.update({"engine_generation": 2, "rules": "./rules.json"})
    for key in ("rules_corpus", "rules_permissive"):
        config.pop(key, None)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (tmp_path / "rules.json").write_text(json.dumps([[["-", "?0", "?0"], ["0"]]]))
    (tmp_path / "rules.json.provenance.json").write_text(json.dumps({"simplipy_version": "0.14.0"}))

    refusal = _refusal(str(tmp_path / "config.yaml"))

    assert isinstance(refusal.__cause__, IncompatibleArtifactError)
    assert str(refusal).startswith(str(refusal.__cause__))  # SimpliPy's reason comes first, unchanged
    assert "mined by simplipy 0.14.0" in str(refusal)
    assert LEGACY_ENGINE_INSTALL in str(refusal)
    assert "do not load another engine" in str(refusal)


def test_a_retired_engine_name_keeps_simplipys_reason() -> None:
    # A generation-1 name is refused before any download; the message adds the install line after SimpliPy's pin.
    refusal = _refusal("dev_7-3")
    assert 'simplipy<0.12' in str(refusal)
    assert LEGACY_ENGINE_INSTALL in str(refusal)


def test_a_served_engine_loads() -> None:
    assert FlashANSRModel.from_config(_model_config("acj-4-llm_0.15")).simplipy_engine is not None
