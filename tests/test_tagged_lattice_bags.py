"""A decoded candidate whose only tags are lattice bags (``<max> x1 x2 </max>``) is tagged and must be converted to
the explicit dialect at the decode boundary. The delimiter-only check let it through, and rendering the result then
failed in ``prefix_to_infix``."""
from types import SimpleNamespace

import pytest

from flash_ansr import FlashANSR
from flash_ansr.data.serialization import TAGGED_DELIMITER_TOKENS, TAGGED_DIALECT_TOKENS, TAGGED_LATTICE_BAGS


class _RecordingEngine:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def to_prefix(self, tokens: list[str]) -> list[str]:
        self.calls.append(list(tokens))
        return ["max", "x1", "x2"]


def _ensure(engine, tokens):  # type: ignore[no-untyped-def]
    host = SimpleNamespace(simplipy_engine=engine, _TAGGED_TOKENS=FlashANSR._TAGGED_TOKENS)
    return FlashANSR._ensure_explicit_dialect(host, tokens)  # type: ignore[arg-type]


def test_dialect_tokens_are_the_delimiters_plus_the_lattice_bags() -> None:
    bags = {token for bag in TAGGED_LATTICE_BAGS.values() for token in bag}
    assert set(TAGGED_DIALECT_TOKENS) == set(TAGGED_DELIMITER_TOKENS) | bags
    assert bags == {"<max>", "</max>", "<min>", "</min>"}


def test_dialect_tokens_match_simplipys_reader() -> None:
    """SimpliPy's readers call a sequence tagged when it carries one of these tokens; a token they add and we miss
    reintroduces the bug."""
    schema = pytest.importorskip("simplipy._schema")
    reader_tokens = getattr(schema, "_TAGGED_DIALECT_TOKENS", None)
    if reader_tokens is None:
        pytest.skip("this SimpliPy does not expose its tagged-token set")
    assert set(TAGGED_DIALECT_TOKENS) == set(reader_tokens)


@pytest.mark.parametrize("tokens", [
    ["<max>", "x1", "x2", "</max>"],
    ["<min>", "x1", "<constant>", "</min>"],
    ["sin", "<max>", "x1", "x2", "</max>"],
])
def test_a_lattice_bag_alone_is_converted(tokens: list[str]) -> None:
    engine = _RecordingEngine()
    assert _ensure(engine, tokens) == ["max", "x1", "x2"]
    assert engine.calls == [tokens]


def test_explicit_sequences_pass_through_untouched() -> None:
    engine = _RecordingEngine()
    tokens = ["max", "x1", "+", "x2", "<constant>"]
    assert _ensure(engine, tokens) is tokens
    assert engine.calls == []


def test_a_real_engine_renders_the_converted_bag() -> None:
    simplipy = pytest.importorskip("simplipy")
    try:
        engine = simplipy.SimpliPyEngine.load("acj-4-llm_0.15", install=False)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no local engine that declares max: {type(exc).__name__}")
    if "max" not in engine.operator_arity:
        pytest.skip("the engine does not declare max")
    explicit = _ensure(engine, ["<add>", "<max>", "x1", "<constant>", "</max>", "x2", "</add>"])
    assert explicit == ["+", "max", "x1", "<constant>", "x2"]
    assert _ensure(engine, ["<max>", "x1", "x2", "x3", "</max>"]) == ["max", "x1", "max", "x2", "x3"]
    assert engine.prefix_to_infix(_ensure(engine, ["<max>", "x1", "x2", "</max>"])) == "max(x1, x2)"
