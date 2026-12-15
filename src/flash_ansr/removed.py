"""Options and formats removed from flash-ansr, refused by name.

A config key or keyword argument that turns a removed feature on fails with a message naming it and the release
that still serves it; written off (``None``, ``False``, ``0``), as older configs write such keys, it is ignored.
Nothing removed is ever silently built without.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

#: The release that runs the models of the IEEE-754 constants format, the published v25.0-T8 models among them.
T8_ERA_PIN = "a model that needs it runs on flash-ansr 0.19.1 with simplipy 0.14.8."
#: For an option of the T8.3 line that has one value now: the last release that builds the others.
PIN_0202 = "flash-ansr 0.20.2 is the last release that builds it."
#: For an option no released model was trained with.
NEVER_RELEASED = "no released model uses it, and this version cannot build it."
#: The same release, said of a model rather than of an option.
T8_ERA_MODELS_PIN = "T8-era models run on flash-ansr 0.19.1 with simplipy 0.14.8."
#: The removed IEEE-754 constants format: its name in tokenizer.yaml and its span opener.
IEEE754_FORMAT_NAME = "ieee754_bytes_f64"
IEEE754_SPAN_TOKEN = "<ieee754>"
#: What a refusal of the IEEE-754 constants format says.
IEEE754_FORMAT_REMOVED = f"the IEEE-754 constants format ({IEEE754_SPAN_TOKEN} spans) was removed. {T8_ERA_MODELS_PIN}"


def ieee754_vocabulary_refusal(what: str) -> str:
    """The message refusing a vocabulary that carries the IEEE-754 span opener (``what``: e.g. "This checkpoint's
    vocabulary")."""
    return f"{what} carries {IEEE754_SPAN_TOKEN}: {IEEE754_FORMAT_REMOVED}"


def is_off(value: Any) -> bool:
    """True for the values older configs write to say a feature is off: ``None``, ``False`` and zero."""
    if value is None or value is False:
        return True
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value == 0
    return False


def refuse_changed(settings: Mapping[str, Any], fixed: Mapping[str, Any], *, where: str,
                   reason: str = PIN_0202, why: Mapping[str, str] | None = None) -> None:
    """Raise ``ValueError`` naming every key of ``fixed`` that ``settings`` sets to another value than its own.

    ``fixed`` maps an option that now has one value to that value. Written with it, as older configs write such
    options, the key is ignored; absent, it means that value. ``reason`` names the release that builds the others;
    ``why`` adds, per key, why the other values went where that does not follow from the option alone.
    """
    why = why or {}
    changed = [key for key in fixed if key in settings and settings[key] != fixed[key]]
    if changed:
        raise ValueError("; ".join(
            f"{where} sets {key}={settings[key]!r}, but {key} is always {fixed[key]!r} now: the other values were "
            f"removed{f' ({why[key]})' if key in why else ''}; {reason}" for key in changed))


def refuse_removed(settings: Mapping[str, Any], removed: Mapping[str, str], *, where: str) -> None:
    """Raise ``ValueError`` naming every key of ``removed`` that ``settings`` turns on.

    ``where`` names what carries the setting (e.g. ``"dataset config"``); ``removed`` maps a key to what was
    removed and the release to use.
    """
    enabled = [key for key in removed if key in settings and not is_off(settings[key])]
    if enabled:
        raise ValueError("; ".join(f"{where} sets {key}={settings[key]!r}, but {removed[key]}" for key in enabled))
