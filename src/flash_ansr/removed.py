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
#: For an option no released model was trained with.
NEVER_RELEASED = "no released model uses it, and this version cannot build it."
#: The span opener of the removed IEEE-754 constants format; a vocabulary that carries it is refused.
IEEE754_SPAN_TOKEN = "<ieee754>"


def is_off(value: Any) -> bool:
    """True for the values older configs write to say a feature is off: ``None``, ``False`` and zero."""
    if value is None or value is False:
        return True
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value == 0
    return False


def refuse_removed(settings: Mapping[str, Any], removed: Mapping[str, str], *, where: str) -> None:
    """Raise ``ValueError`` naming every key of ``removed`` that ``settings`` turns on.

    ``where`` names what carries the setting (e.g. ``"dataset config"``); ``removed`` maps a key to what was
    removed and the release to use.
    """
    enabled = [key for key in removed if key in settings and not is_off(settings[key])]
    if enabled:
        raise ValueError("; ".join(f"{where} sets {key}={settings[key]!r}, but {removed[key]}" for key in enabled))
