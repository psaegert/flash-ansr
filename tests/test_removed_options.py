"""Removed options are refused by name, with the release that still serves them; written off, they are ignored."""
from types import SimpleNamespace

import pytest

from flash_ansr.model.flash_ansr_model import FlashANSRModel
from flash_ansr.removed import is_off, refuse_removed
from flash_ansr.utils.generation import SoftmaxSamplingConfig

PIN = "flash-ansr 0.19.1 with simplipy 0.14.8"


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
        with pytest.raises(ValueError, match=f"constrain_ieee754=True, but the IEEE-754 constants format.*{PIN}"):
            SoftmaxSamplingConfig(constrain_ieee754=True)

    def test_written_off_they_are_ignored(self) -> None:
        kwargs = SoftmaxSamplingConfig(emission=None, constrain_ieee754=False).to_kwargs()
        assert "emission" not in kwargs and "constrain_ieee754" not in kwargs

    def test_an_unknown_keyword_is_still_a_type_error(self) -> None:
        with pytest.raises(TypeError, match="no_such_option"):
            SoftmaxSamplingConfig(no_such_option=1)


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
