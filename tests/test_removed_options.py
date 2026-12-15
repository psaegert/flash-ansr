"""Removed options are refused by name, with the release that still serves them; written off, they are ignored."""
from types import SimpleNamespace

import pytest

from test_task_blocks import _source

from flash_ansr import FlashANSRDataset, get_path
from flash_ansr.data.data import FIXED_DATASET_SETTINGS
from flash_ansr.model.flash_ansr_model import FIXED_MODEL_SETTINGS, REMOVED_MODEL_KEYS, FlashANSRModel
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.removed import is_off, refuse_removed
from flash_ansr.train.train import FIXED_TRAIN_SETTINGS, REMOVED_TRAIN_KEYS, Trainer
from flash_ansr.utils.config_io import load_config
from flash_ansr.utils.generation import SoftmaxSamplingConfig

PIN = "flash-ansr 0.19.1 with simplipy 0.14.8"
PIN_0202 = "flash-ansr 0.20.2 is the last release that builds it"


class TestHelper:
    @pytest.mark.parametrize("value", [None, False, 0, 0.0])
    def test_off_values(self, value: object) -> None:
        assert is_off(value)

    @pytest.mark.parametrize("value", [True, 1, 0.2, "fittable", "explicit", {}, {"p": 0.5}])
    def test_on_values(self, value: object) -> None:
        assert not is_off(value)

    def test_every_enabled_key_is_named(self) -> None:
        with pytest.raises(ValueError, match="cfg sets a=1, but gone A; cfg sets b=True, but gone B"):
            refuse_removed({"a": 1, "b": True, "c": None}, {"a": "gone A", "b": "gone B", "c": "gone C"}, where="cfg")


class TestSamplingConfig:
    @pytest.mark.parametrize("emission", ["fittable", "skeleton", "constants"])
    def test_emission_is_refused(self, emission: str) -> None:
        with pytest.raises(ValueError, match=f"softmax_sampling config sets emission='{emission}'.*{PIN}"):
            SoftmaxSamplingConfig(emission=emission)

    def test_constrain_ieee754_is_refused(self) -> None:
        with pytest.raises(ValueError, match=f"constrain_ieee754=True, but the decode-time grammar.*{PIN}"):
            SoftmaxSamplingConfig(constrain_ieee754=True)

    def test_written_off_they_are_ignored(self) -> None:
        kwargs = SoftmaxSamplingConfig(emission=None, constrain_ieee754=False).to_kwargs()
        assert "emission" not in kwargs and "constrain_ieee754" not in kwargs

    def test_an_unknown_keyword_is_still_a_type_error(self) -> None:
        with pytest.raises(TypeError, match="no_such_option"):
            SoftmaxSamplingConfig(no_such_option=1)


class TestHybridConfig:
    def test_emission_is_refused(self) -> None:
        from flash_ansr.hybrid import HybridConfig
        with pytest.raises(ValueError, match=f"HybridConfig sets emission='fittable', but the emission option.*{PIN}"):
            HybridConfig(emission="fittable")

    def test_emission_written_off_is_ignored(self) -> None:
        from flash_ansr.hybrid import HybridConfig
        assert HybridConfig(emission=None).draws == HybridConfig().draws


class TestPromptOptions:
    # The refusal is the first thing complexity_prefix does, so it needs no model behind it.
    _model = SimpleNamespace()

    def test_hypothesize_is_refused(self) -> None:
        with pytest.raises(ValueError, match=f"complexity_prefix sets hypothesize=True, but hypothesized.*{PIN}"):
            FlashANSRModel.complexity_prefix(self._model, 40, hypothesize=True)  # type: ignore[arg-type]

    @pytest.mark.parametrize("mask", ["all", "fittable"])
    def test_mask_is_refused(self, mask: str) -> None:
        with pytest.raises(ValueError, match=f"complexity_prefix sets mask='{mask}', but the mask modes.*{PIN}"):
            FlashANSRModel.complexity_prefix(self._model, 40, mask=mask)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def t83_tokenizer() -> Tokenizer:
    return Tokenizer.from_config(get_path("configs", "v25.0-T8.3-120M", "tokenizer.yaml"))


class TestDatasetOptions:
    @pytest.mark.parametrize("key, value, removed", [
        ("predict_y_block", {"p_present": 0.3, "p_conditional": 0.5, "min_n_support": 8}, "<predict_y> block.*" + PIN),
        ("residual_block", {"p_present": 0.3, "p_conditional": 0.5, "min_n_support": 8},
         "<predict_residual> block.*" + PIN),
        ("mask_block", {"p_mask_all": 0.05, "p_mask_fittable": 0.05, "p_partial": 0.1, "p_placeheld": 0.5,
                        "p_predict_constants_flagged": 0.5, "p_predict_constants_partial": 0.9},
         "mask modes and the <predict_constants> block.*" + PIN),
        ("noise_block", {"p_present": 0.1, "p_hypothesize": 0.25}, "noise block was removed; no released model"),
        ("preprocessor", {"prompt": {"prompt_feature": {"prompt_probability": 1.0}}},
         "training-time prompt preprocessing was removed: flash-ansr 0.20.2 already refused it"),
    ])
    def test_a_removed_block_is_refused(self, t83_tokenizer: Tokenizer, key: str, value: dict, removed: str) -> None:
        with pytest.raises(ValueError, match=f"FlashANSRDataset sets {key}=.*{removed}"):
            FlashANSRDataset(source=_source(), tokenizer=t83_tokenizer, target_dialect="tagged",
                             **{key: value})
        # the config path refuses before it builds anything
        with pytest.raises(ValueError, match=f"dataset config sets {key}=.*{removed}"):
            FlashANSRDataset.from_config({"source": {}, "tokenizer": {}, key: value})

    @pytest.mark.parametrize("key", ["predict_y_block", "residual_block", "mask_block", "noise_block", "preprocessor"])
    def test_a_removed_block_written_off_is_ignored(self, t83_tokenizer: Tokenizer, key: str) -> None:
        with FlashANSRDataset(source=_source(), tokenizer=t83_tokenizer, target_dialect="tagged",
                              **{key: None}):
            pass

    def test_hypothesized_complexity_is_refused(self, t83_tokenizer: Tokenizer) -> None:
        with pytest.raises(ValueError, match=f"complexity_block sets p_hypothesize=0.2, but hypothesized.*{PIN}"):
            FlashANSRDataset(source=_source(), tokenizer=t83_tokenizer, target_dialect="tagged",
                             complexity_block={"p_present": 0.4, "p_hypothesize": 0.2})

    def test_a_zero_p_hypothesize_is_ignored(self, t83_tokenizer: Tokenizer) -> None:
        with FlashANSRDataset(source=_source(), tokenizer=t83_tokenizer, target_dialect="tagged",
                              complexity_block={"p_present": 0.4, "p_hypothesize": 0.0}) as dataset:
            assert dataset.complexity_block is not None and "p_hypothesize" not in dataset.complexity_block


class TestTargetDialect:
    def test_the_explicit_dialect_is_refused(self, t83_tokenizer: Tokenizer) -> None:
        with pytest.raises(ValueError, match="FlashANSRDataset sets target_dialect='explicit', but the explicit target "
                                             f"dialect was removed.*{PIN}"):
            FlashANSRDataset(source=_source(), tokenizer=t83_tokenizer, target_dialect="explicit")
        # the config path refuses before it builds anything
        with pytest.raises(ValueError, match=f"dataset config sets target_dialect='explicit'.*{PIN}"):
            FlashANSRDataset.from_config({"source": {}, "tokenizer": {},
                                          "target_dialect": "explicit"})

    def test_an_unknown_dialect_is_refused(self, t83_tokenizer: Tokenizer) -> None:
        with pytest.raises(ValueError, match="Unknown target_dialect 'prefix'"):
            FlashANSRDataset(source=_source(), tokenizer=t83_tokenizer, target_dialect="prefix")

    @pytest.mark.parametrize("value", [None, "tagged"])
    def test_tagged_or_unset_is_the_one_dialect(self, t83_tokenizer: Tokenizer, value: "str | None") -> None:
        with FlashANSRDataset(source=_source(), tokenizer=t83_tokenizer, target_dialect=value):
            pass


#: The vocabulary the model configs here are built with.
T83_TOKENIZER = get_path("configs", "v25.0-T8.3-120M", "tokenizer.yaml")


def _test_model_config() -> dict:
    config = load_config(get_path("configs", "test", "model.yaml"))
    config["tokenizer"] = T83_TOKENIZER
    return config


class TestModelOptions:
    @pytest.mark.parametrize("key", sorted(REMOVED_MODEL_KEYS))
    def test_a_removed_option_is_refused_by_name_when_on(self, key: str) -> None:
        config = _test_model_config()
        config[key] = True
        with pytest.raises(ValueError, match=key):
            FlashANSRModel.from_config(config)

    def test_a_removed_option_set_false_is_ignored(self) -> None:
        # older configs write the options as false; such a config builds the model it always built
        config = _test_model_config()
        plain = FlashANSRModel.from_config(dict(config))
        config.update({key: False for key in REMOVED_MODEL_KEYS})
        model = FlashANSRModel.from_config(config)
        assert set(model.state_dict()) == set(plain.state_dict())


class TestTrainOptions:
    @pytest.mark.parametrize("key", sorted(REMOVED_TRAIN_KEYS))
    def test_a_removed_option_is_refused_by_name_when_set(self, key: str) -> None:
        with pytest.raises(ValueError, match=f"train config sets {key}="):
            Trainer.from_config({key: {"encoder_mask_query_norms": "a reason"}})

    @pytest.mark.parametrize("key", sorted(FIXED_TRAIN_SETTINGS))
    def test_another_value_is_refused_by_name(self, key: str) -> None:
        with pytest.raises(ValueError, match=f"train config sets {key}=.*{PIN_0202}"):
            Trainer.from_config({key: _other(FIXED_TRAIN_SETTINGS[key])})


def _other(value: object) -> object:
    """A value an option with one value no longer takes."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value // 2 if value else 1
    return {"zero": "nan_bits", "rms": "layer", "rms_set": "set", "pre": "post",
            "cross_attention": "prefix", "margin": "softmax"}[value]


def _shapes(model: FlashANSRModel) -> dict:
    return {name: tuple(tensor.shape) for name, tensor in model.state_dict().items()}


class TestFixedModelOptions:
    @pytest.mark.parametrize("key", sorted(FIXED_MODEL_SETTINGS))
    def test_another_value_is_refused_by_name(self, key: str) -> None:
        config = _test_model_config()
        config[key] = _other(FIXED_MODEL_SETTINGS[key])
        with pytest.raises(ValueError, match=f"model config sets {key}=.*{PIN_0202}"):
            FlashANSRModel.from_config(config)

    def test_the_value_written_out_is_ignored(self) -> None:
        # older configs write every option; one that writes the one value builds the model it always built
        config = _test_model_config()
        plain = FlashANSRModel.from_config(dict(config))
        config.update(FIXED_MODEL_SETTINGS)
        assert _shapes(FlashANSRModel.from_config(config)) == _shapes(plain)


class TestFixedDatasetOptions:
    @pytest.mark.parametrize("key", sorted(FIXED_DATASET_SETTINGS))
    def test_another_value_is_refused_by_name(self, t83_tokenizer: Tokenizer, key: str) -> None:
        value = _other(FIXED_DATASET_SETTINGS[key])
        with pytest.raises(ValueError, match=f"FlashANSRDataset sets {key}=.*{PIN_0202}"):
            FlashANSRDataset(source=_source(), tokenizer=t83_tokenizer, **{key: value})
        with pytest.raises(ValueError, match=f"dataset config sets {key}=.*{PIN_0202}"):
            FlashANSRDataset.from_config({"source": {}, "tokenizer": {}, key: value})

    def test_the_value_written_out_is_ignored(self, t83_tokenizer: Tokenizer) -> None:
        with FlashANSRDataset(source=_source(), tokenizer=t83_tokenizer, **FIXED_DATASET_SETTINGS):
            pass

    def test_the_padding_refusal_says_why(self) -> None:
        with pytest.raises(ValueError, match=r"padding='random'.*\(random padding needed nan_bits absent inputs"):
            FlashANSRDataset.from_config({"source": {}, "tokenizer": {}, "padding": "random"})
