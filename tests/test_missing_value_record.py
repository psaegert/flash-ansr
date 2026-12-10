"""The record of whether a model was trained with missing values (``trained_with_missing_values`` in model.yaml).

fit() takes NaN in X as a missing value only from a model whose encoder was trained on instances with missing values.
The trainer writes the record into every checkpoint's model.yaml from its training data's ``missing_values`` prior; a
checkpoint saved before the record existed is marked with :func:`record_trained_with_missing_values`.
"""
import shutil

import pytest
import yaml

from flash_ansr import FlashANSRModel, get_path
from flash_ansr.data.missing_values import RECORD_KEY, record_trained_with_missing_values, shows_missing_values

PRIOR = {"p_instance": 0.3, "rate_min": 0.05, "rate_max": 0.3}


def _checkpoint(tmp_path, absent="zero", missing_values=None):  # type: ignore[no-untyped-def]
    """A directory laid out like a training checkpoint: model.yaml (with its comments), its tokenizer, and the
    dataset_train.yaml of the run."""
    directory = tmp_path / "checkpoint_1"
    directory.mkdir(parents=True)
    text = open(get_path("configs", "test", "model.yaml")).read()
    text = text.replace("encoder_absent_inputs: zero", f"encoder_absent_inputs: {absent}")
    (directory / "model.yaml").write_text(text)
    shutil.copy(get_path("configs", "test", "tokenizer.yaml"), directory / "tokenizer.yaml")
    data = {"padding": "zero", "absent_inputs": absent}
    if missing_values is not None:
        data["missing_values"] = missing_values
    (directory / "dataset_train.yaml").write_text(yaml.safe_dump(data))
    return directory


def _built(directory) -> FlashANSRModel:  # type: ignore[no-untyped-def]
    config = yaml.safe_load((directory / "model.yaml").read_text())
    config["simplipy_engine"] = "acj-4-llm_0.15"
    config["tokenizer"] = str(directory / "tokenizer.yaml")
    return FlashANSRModel.from_config(config)


def test_a_model_without_the_record_was_not_trained_with_missing_values(tmp_path):
    assert _built(_checkpoint(tmp_path)).trained_with_missing_values is False


def test_the_record_is_read_off_the_training_data_and_keeps_the_file(tmp_path):
    directory = _checkpoint(tmp_path, missing_values=PRIOR)
    before = (directory / "model.yaml").read_text()
    before += "" if before.endswith("\n") else "\n"
    assert record_trained_with_missing_values(str(directory)) is True
    after = (directory / "model.yaml").read_text()
    assert after.startswith(before), "every line of the file, comments included, is kept"
    assert after[len(before):] == f"{RECORD_KEY}: true\n"
    assert _built(directory).trained_with_missing_values is True
    # written again (every checkpoint of a run), the record replaces its own line
    assert record_trained_with_missing_values(str(directory), trained=False) is False
    assert (directory / "model.yaml").read_text() == before + f"{RECORD_KEY}: false\n"


def test_complete_training_data_records_false(tmp_path):
    assert record_trained_with_missing_values(str(_checkpoint(tmp_path))) is False
    never = _checkpoint(tmp_path / "b", missing_values={**PRIOR, "p_instance": 0.0})
    assert record_trained_with_missing_values(str(never)) is False, "a prior that never fires shows no missing value"
    assert not shows_missing_values(None)


def test_only_the_zero_encoding_can_have_been_trained_with_missing_values(tmp_path):
    directory = _checkpoint(tmp_path, absent="nan_bits")
    with pytest.raises(ValueError, match="encoder_absent_inputs: zero"):
        record_trained_with_missing_values(str(directory), trained=True)
    config = yaml.safe_load((directory / "model.yaml").read_text())
    config.update(simplipy_engine="acj-4-llm_0.15", tokenizer=str(directory / "tokenizer.yaml"),
                  trained_with_missing_values=True)
    with pytest.raises(ValueError, match="encoder_absent_inputs: zero"):
        FlashANSRModel.from_config(config)


def test_without_the_training_data_the_value_must_be_given(tmp_path):
    directory = _checkpoint(tmp_path)
    (directory / "dataset_train.yaml").unlink()
    with pytest.raises(FileNotFoundError, match="trained=True or trained=False"):
        record_trained_with_missing_values(str(directory))
    assert record_trained_with_missing_values(str(directory), trained=True) is True


@pytest.mark.parametrize("missing_values", [None, PRIOR])
def test_the_trainer_writes_the_record_into_every_checkpoint(tmp_path, missing_values):
    from flash_ansr.train import Trainer

    cfg_dir = tmp_path / "cfg"
    shutil.copytree(get_path("configs", "test"), cfg_dir)
    if missing_values is not None:
        data_yaml = cfg_dir / "dataset_train.yaml"
        data_cfg = yaml.safe_load(data_yaml.read_text())
        data_cfg["missing_values"] = missing_values
        data_yaml.write_text(yaml.safe_dump(data_cfg))
    trainer = Trainer.from_config(str(cfg_dir / "train.yaml"))
    trainer._save_checkpoint(1, str(tmp_path / "run"))
    saved = yaml.safe_load((tmp_path / "run" / "checkpoint_1" / "model.yaml").read_text())
    assert saved[RECORD_KEY] is (missing_values is not None)
