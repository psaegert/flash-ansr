"""The constants-format check at tokenizer construction and at load.

This build serves one constants format, ``uint_frac_masked``. A vocabulary of the removed IEEE-754 format is
refused by name -- by its declared ``constants_format`` or, for a vocabulary that declares nothing (one stored
beside a checkpoint), by its ``<ieee754>`` span opener -- and the message names the release that runs it.
"""
import copy

import pytest

from flash_ansr import get_path
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.utils import numerals
from flash_ansr.utils.config_io import load_config

#: The release a refusal names.
PIN = "flash-ansr 0.19.1 with simplipy 0.14.8"

#: Configurations this build serves.
SERVED = ("test", "v25.0-T8.3-XS", "v25.0-T8.3-S", "v25.0-T8.3-M", "v25.0-T8.3-L")


def _ieee_vocabulary() -> dict:
    """The test vocabulary with the IEEE-754 format's tokens in place of the integer-fraction ones."""
    config = copy.deepcopy(load_config(get_path("configs", "test", "tokenizer.yaml")))
    numeral_tokens = set(numerals.NUMERAL_SPECIAL_TOKENS)
    config["special_tokens"] = [t for t in config["special_tokens"] if t not in numeral_tokens]
    config["special_tokens"] += ["<ieee754>", "</ieee754>", *(f"<b{value:02x}>" for value in range(256))]
    del config["constants_format"]
    return config


def _declared_ieee_vocabulary() -> dict:
    """The IEEE-754 vocabulary as the format's tokenizer configs wrote it, with the format declared."""
    return {**_ieee_vocabulary(), "constants_format": "ieee754_bytes_f64"}


@pytest.mark.parametrize("name", SERVED)
def test_served_configs_carry_the_format(name: str) -> None:
    config = load_config(get_path("configs", name, "tokenizer.yaml"))
    assert config["constants_format"] == numerals.CONSTANTS_FORMAT
    tokenizer = Tokenizer.from_config(config)
    assert tokenizer.constants_format == numerals.CONSTANTS_FORMAT
    assert all(token in tokenizer for token in numerals.NUMERAL_SPECIAL_TOKENS)
    assert "<ieee754>" not in tokenizer and "<b00>" not in tokenizer


def test_an_ieee_format_config_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="constants_format='ieee754_bytes_f64'") as error:
        Tokenizer.from_config(_declared_ieee_vocabulary())
    assert "<ieee754>" in str(error.value) and f"T8-era models run on {PIN}" in str(error.value)


def test_a_model_with_an_ieee_vocabulary_is_refused_when_it_is_built() -> None:
    """``FlashANSR.load`` builds the model from its config first, so a checkpoint of the format stops there, before
    any weights are read."""
    from flash_ansr import FlashANSRModel

    config = load_config(get_path("configs", "v25.0-T8.3-M", "model.yaml"))
    config["tokenizer"] = _declared_ieee_vocabulary()
    with pytest.raises(ValueError, match="<ieee754>") as error:
        FlashANSRModel.from_config(config)
    assert f"T8-era models run on {PIN}" in str(error.value)


def test_an_undeclared_ieee_vocabulary_is_refused_by_its_span_opener() -> None:
    with pytest.raises(ValueError, match="<ieee754>") as error:
        Tokenizer.from_config(_ieee_vocabulary())
    assert f"T8-era models run on {PIN}" in str(error.value)


def test_an_ieee_vocabulary_is_refused_beside_the_numeral_tokens() -> None:
    config = _ieee_vocabulary()
    config["special_tokens"] += list(numerals.NUMERAL_SPECIAL_TOKENS)
    config["constants_format"] = numerals.CONSTANTS_FORMAT
    with pytest.raises(ValueError, match="<ieee754>"):
        Tokenizer.from_config(config)


def test_a_checkpoint_with_an_ieee_vocabulary_is_refused_at_load() -> None:
    """``FlashANSR`` re-checks the vocabulary it was handed, so a tokenizer built from a bare token list (which
    bypasses ``Tokenizer.from_config``) is refused too, before any compute."""
    from types import SimpleNamespace

    from flash_ansr import FlashANSR

    config = _ieee_vocabulary()
    tokenizer = Tokenizer(vocab=config["operators"] + config["variables"], special_tokens=config["special_tokens"])
    host = SimpleNamespace(tokenizer=tokenizer, generation_config=None, flash_ansr_model=None)
    with pytest.raises(ValueError, match="This checkpoint's vocabulary carries <ieee754>") as error:
        FlashANSR._validate_checkpoint(host)  # type: ignore[arg-type]
    assert PIN in str(error.value)


def test_a_vocabulary_without_the_format_is_refused_at_load() -> None:
    from types import SimpleNamespace

    from flash_ansr import FlashANSR

    tokenizer = Tokenizer(vocab=["sin", "x1"], special_tokens=["<pad>", "<bos>", "<eos>", "<constant>"])
    host = SimpleNamespace(tokenizer=tokenizer, generation_config=None, flash_ansr_model=None)
    with pytest.raises(ValueError, match="<frac>"):
        FlashANSR._validate_checkpoint(host)  # type: ignore[arg-type]
