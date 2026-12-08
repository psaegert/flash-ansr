"""The noise block (owner 2026-12-05): the noise model that generated the data, as a task block like complexity.

Prompted, the caller states a known noise model (compact ``<float>`` values, harness-owned). Hypothesized, the model
writes it after the ``<hypothesize>`` licence, before the expression, so every sampled candidate carries its own
hypothesis, and the constant fitting can score that candidate under it
(``symbolic_data.noise_registry.log_density``; inference side: later).

The block states the BASE noise of every noised coordinate -- y, and each input with errors -- in one grammar. The
families and their parameters come from symbolic-data's noise registry, the single source of truth: a family added
there is simulated, written, tokenized (:data:`NOISE_TOKENS`) and scored without a second list here. Outliers are not
in the block: they are a hypothesis of their own, sampled from the outlier head in a pre-pass before the decoder
(owner 2026-12-05).

Grammar (``f`` = a float: compact ``<float>`` prompted, an ``<ieee754>`` span hypothesized; ``VARIABLE`` = an input's
variable token)::

    <noise> <clean> </noise>
    <noise> COORDINATE [<xnoise> GROUP+] </noise>

    COORDINATE = MODEL f_level
    GROUP      = VARIABLE+ MODEL f_level+         (one level per variable, in the same order)
    MODEL      = [<composed> f_floor] <structure> PARAMS <shape> PARAMS
    PARAMS     = each of the family's registry parameters in order: f for a number, VARIABLE for a column

The first COORDINATE is y's. Inputs whose stated models agree except for the level form one GROUP: the model is
written once, then one level per input (owner 2026-12-06). This is lossless, and it follows the simulator, which draws
one model for all noised inputs half of the time (one instrument) and a level per input. Groups are ordered by their
first input and the inputs of a group by column; a group of one input is a plain ``VARIABLE COORDINATE``. Grouping
saves the model's tokens on every input after the first: a hypothesized number is an ``<ieee754>`` span of 10
tokens, so a composed model with a parameter on each side costs 33. Every value is scale-free (levels relative to the
coordinate's robust spread, the input slope on ranks), so exact changes of units leave the block unchanged. Values are
rounded to 5 significant bits (relative error <= 1/32): a hypothesis needs no more, and the low mantissa bytes of a
continuous draw would be unpredictable loss.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

try:    # symbolic-data >= the noise registry (0.19.0+noisebars3); older releases have no structure x shape model
    from symbolic_data.noise_registry import SHAPES, STRUCTURES, Param, check_model
except ImportError:     # pragma: no cover - exercised only against an older symbolic-data
    SHAPES, STRUCTURES, Param, check_model = {}, {}, Any, None  # type: ignore[assignment]

#: Whether the installed symbolic-data has the noise registry (the noise block needs it).
HAS_NOISE_REGISTRY = bool(STRUCTURES)

NOISE_START_TOKEN = "<noise>"
NOISE_END_TOKEN = "</noise>"
NOISE_CLEAN_TOKEN = "<clean>"
NOISE_COMPOSED_TOKEN = "<composed>"
NOISE_X_TOKEN = "<xnoise>"
_STRUCTURE_BY_TOKEN = {f"<{name}>": family for name, family in STRUCTURES.items()}
_SHAPE_BY_TOKEN = {f"<{name}>": family for name, family in SHAPES.items()}
NOISE_TOKENS = (NOISE_START_TOKEN, NOISE_END_TOKEN, NOISE_CLEAN_TOKEN, NOISE_COMPOSED_TOKEN, NOISE_X_TOKEN,
                *_STRUCTURE_BY_TOKEN, *_SHAPE_BY_TOKEN)

#: An item of the block: a symbol (value None) or a number (token None).
Item = tuple["str | None", "float | None"]

__all__ = ["NOISE_START_TOKEN", "NOISE_END_TOKEN", "NOISE_TOKENS", "HAS_NOISE_REGISTRY", "quantize", "noise_items", "parse_noise_items",
           "resolve_columns"]


def quantize(value: float) -> float:
    """Round to 5 significant bits: the IEEE-754 spelling then ends in zero bytes."""
    if value == 0.0 or not math.isfinite(value):
        return float(value)
    mantissa, exponent = math.frexp(value)
    return math.ldexp(round(mantissa * 32.0) / 32.0, exponent)


def _param_item(param: Param, value: Any, variables: Sequence[str]) -> Item:
    if value is None:
        raise ValueError(f"noise block: the draw lacks {param.key}")
    if param.kind == "column":
        return str(variables[int(value)]), None
    return None, quantize(float(value))


def _coordinate_items(model: Mapping[str, Any], variables: Sequence[str]) -> list[Item]:
    structure, shape = STRUCTURES[model["structure"]], SHAPES[model["shape"]]
    items: list[Item] = []
    if model.get("composed"):
        items += [(NOISE_COMPOSED_TOKEN, None), (None, quantize(float(model["floor_level"])))]
    items.append((f"<{structure.name}>", None))
    items += [_param_item(p, model.get(p.key), variables) for p in structure.params]
    items.append((f"<{shape.name}>", None))
    items += [_param_item(p, model.get(p.key), variables) for p in shape.params]
    items.append((None, quantize(float(model["level"]))))
    return items


def noise_items(draw: Any, variables: Sequence[str]) -> list[Item] | None:
    """The block's items from a problem's realized noise draw (``Problem.noise``); None when the draw is not of the
    structure x shape model (a legacy mixture or a scalar level), which the block cannot state. A structure x shape
    draw naming a family the registry lacks raises: the two can never disagree silently."""
    if not isinstance(draw, dict):
        return None
    if draw.get("type") == "clean":
        return [(NOISE_CLEAN_TOKEN, None)]
    if "structure" not in draw and "shape" not in draw:
        return None
    for model in (draw, *(draw.get("x") or {}).values()):
        if model.get("structure") not in STRUCTURES or model.get("shape") not in SHAPES:
            raise ValueError(f"noise block: the draw names {model.get('structure')!r} x {model.get('shape')!r}, "
                             f"which symbolic-data's noise registry does not know")
    items = _coordinate_items(draw, variables)
    x_draws = draw.get("x") or {}
    if x_draws:
        items.append((NOISE_X_TOKEN, None))
        # inputs whose stated models (rounded, as written) agree except for the level share one group
        groups: dict[tuple[Item, ...], list[tuple[int, Item]]] = {}
        for j in sorted(int(k) for k in x_draws):
            coordinate = _coordinate_items(x_draws[str(j)], variables)
            groups.setdefault(tuple(coordinate[:-1]), []).append((j, coordinate[-1]))
        for model, members in groups.items():
            items += [(str(variables[j]), None) for j, _ in members]
            items += list(model)
            items += [level for _, level in members]
    return items


def parse_noise_items(items: Sequence[Item]) -> dict[str, Any]:
    """Inverse of :func:`noise_items` (up to the rounding): y's model as a dict in registry keys (column parameters
    as variable names), with ``x`` mapping each input's variable to its model. Raises ValueError on a malformed block,
    so a generated hypothesis that breaks the grammar -- or names a combination the registry refuses -- is caught,
    not guessed at."""
    it = list(items)
    pos = 0
    grammar = set(NOISE_TOKENS)

    def take_symbol() -> str:
        nonlocal pos
        if pos >= len(it) or it[pos][0] is None:
            raise ValueError(f"noise block: expected a symbol at item {pos}")
        pos += 1
        return str(it[pos - 1][0])

    def take_variable() -> str:
        name = take_symbol()
        if name in grammar:
            raise ValueError(f"noise block: expected a variable at item {pos - 1}, got {name!r}")
        return name

    def take_number() -> float:
        nonlocal pos
        if pos >= len(it) or it[pos][1] is None or it[pos][0] is not None:
            raise ValueError(f"noise block: expected a number at item {pos}")
        pos += 1
        return float(it[pos - 1][1])  # type: ignore[arg-type]

    def take_model(first: str, on_input: bool) -> dict[str, Any]:
        """MODEL: a coordinate's model without its level."""
        model: dict[str, Any] = {"composed": False, "floor_level": None}
        if first == NOISE_COMPOSED_TOKEN:
            model.update(composed=True, floor_level=take_number())
            first = take_symbol()
        structure = _STRUCTURE_BY_TOKEN.get(first)
        if structure is None or (on_input and not structure.on_inputs):
            raise ValueError(f"noise block: {first!r} is not a structure{' of an input' if on_input else ''}")
        model["structure"] = structure.name
        for p in structure.params:
            model[p.key] = take_variable() if p.kind == "column" else take_number()
        token = take_symbol()
        shape = _SHAPE_BY_TOKEN.get(token)
        if shape is None:
            raise ValueError(f"noise block: unknown shape {token!r}")
        model.update(shape=shape.name, shape_param=None)
        for p in shape.params:
            model[p.key] = take_number()
        return model

    def with_level(model: dict[str, Any]) -> dict[str, Any]:
        model = dict(model, level=take_number())
        try:
            check_model(model)
        except ValueError as exc:
            raise ValueError(f"noise block: {exc}") from exc
        return model

    first = take_symbol()
    if first == NOISE_CLEAN_TOKEN:
        if pos != len(it):
            raise ValueError("noise block: <clean> stands alone")
        return {"type": "clean"}
    out = with_level(take_model(first, on_input=False))
    out["x"] = {}
    if pos < len(it):
        if take_symbol() != NOISE_X_TOKEN:
            raise ValueError("noise block: only <xnoise> may follow y's model")
        while pos < len(it):
            names = [take_variable()]
            while pos < len(it) and it[pos][0] is not None and it[pos][0] not in grammar:
                names.append(take_variable())
            model = take_model(take_symbol(), on_input=True)
            for name in names:
                if name in out["x"] or names.count(name) > 1:
                    raise ValueError(f"noise block: {name!r} is stated twice")
                out["x"][name] = with_level(model)
        if not out["x"]:
            raise ValueError("noise block: <xnoise> names at least one input")
    return out


def resolve_columns(model: Mapping[str, Any], variables: Sequence[str]) -> dict[str, Any]:
    """A parsed coordinate model with its column parameters as indices into ``variables`` -- what
    ``symbolic_data.noise_registry.log_density`` takes."""
    out = dict(model)
    out.pop("x", None)
    for p in (*STRUCTURES[out["structure"]].params, *SHAPES[out["shape"]].params):
        if p.kind == "column":
            if out[p.key] not in variables:
                raise ValueError(f"noise block: {out[p.key]!r} is not an input of this problem")
            out[p.key] = list(variables).index(out[p.key])
    return out
