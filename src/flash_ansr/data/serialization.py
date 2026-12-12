"""Target serialization for training sequences.

The literal sites of a skeleton are written in the integer-fraction format (:mod:`flash_ansr.utils.numerals`):
a fittable literal is ``<constant>``, a structural number an integer token or ``<frac> <p> <q>``. No expression
token carries a value on the numeric channel. The compact ``<float>`` token carries the numbers a CALLER supplies
(the stated complexity) and never appears inside an expression.
"""
import re
from typing import Iterable, Sequence

#: The compact-constant token. Deliberately the EXISTING ``<float>`` special (it already
#: carries a value on the numeric channel in the prompt-serialization path); no new token.
COMPACT_CONSTANT_TOKEN = "<float>"

# The task-block grammar: the harness owns the structure and every token of the stated complexity is force-fed
# and loss-masked.
COMPLEXITY_START_TOKEN = "<complexity>"
COMPLEXITY_END_TOKEN = "</complexity>"
# A stated complexity RANGE: <complexity> <range> <float> <float> </complexity>, lower then upper bound; the marker
# tells it apart from the (mean, spread) pair, which has the same two <float>s.
COMPLEXITY_RANGE_TOKEN = "<range>"

#: The valueless placeholder of a free parameter: simplipy's native `<constant>`, so emitted
#: skeletons feed collection/to_skeleton/refit without a rename shim. Inside the worker the
#: serializer's None-entry support tells value slots from placeholders; in finished targets
#: every remaining `<constant>` IS a placeholder.
MASKED_CONSTANT_TOKEN = "<constant>"

COMPLEXITY_TOKENS = (COMPLEXITY_START_TOKEN, COMPLEXITY_END_TOKEN)

#: The tagged canonical dialect's delimiter set (verified against a live generation-2
#: engine by the v24 template tests). ``<sub>`` and ``<div>`` are role markers inside
#: their enclosing bag, not paired tags.
TAGGED_DELIMITER_TOKENS = ("<add>", "</add>", "<sub>", "<mul>", "</mul>", "<div>")

#: The lattice bags of the tagged dialect, by operator: an engine that declares ``max`` / ``min``
#: spells them ``<max> ... </max>`` / ``<min> ... </min>`` (SimpliPy 0.15). Only such engines
#: emit them, so they are not part of the delimiter set every tagged tokenizer must carry.
TAGGED_LATTICE_BAGS = {"max": ("<max>", "</max>"), "min": ("<min>", "</min>")}

#: Every token whose presence makes a sequence TAGGED -- the delimiters plus the lattice bags,
#: the same set SimpliPy's readers use to tell the dialects apart. A sequence whose only tags
#: are lattice bags (``<max> x1 x2 </max>``) is tagged too.
TAGGED_DIALECT_TOKENS = TAGGED_DELIMITER_TOKENS + tuple(token for bag in TAGGED_LATTICE_BAGS.values() for token in bag)

#: The operators the tagged dialect writes only as bags: ``+`` and ``-`` as ``<add> ... <sub> ... </add>``, ``*``
#: and ``/`` as ``<mul> ... <div> ... </mul>``, and ``inv`` as the bag whose one member is its ``<div>`` section
#: (``inv x1`` is ``<mul> <div> x1 </mul>``). A tagged target never holds them as tokens.
TAGGED_BAG_OPERATORS = ("+", "-", "*", "/", "inv")


def tagged_target_tokens(engine_operators: Iterable[str]) -> set[str]:
    """The operator-side tokens a tagged canonical target can hold, for an engine with these operators.

    Every engine operator except those the dialect writes as bags (:data:`TAGGED_BAG_OPERATORS`, and ``max`` /
    ``min`` where the engine declares them), plus the delimiters and the lattice bags of the declared ``max`` /
    ``min``. ``neg`` stays: the tagged dialect writes a lone negation as ``neg x``.

    This holds for a TAGGED input to ``simplify``, which is what the stream gives it (the catalog's simplified
    expression through ``to_tagged``). An input with no bag at all reads as the explicit dialect and is answered
    explicitly: ``tagged_canonical`` of the raw ``pow x1 -2`` is ``inv pow x1 2``.
    """
    operators = set(engine_operators)
    tokens = {operator for operator in operators
              if operator not in TAGGED_BAG_OPERATORS and operator not in TAGGED_LATTICE_BAGS}
    tokens.update(TAGGED_DELIMITER_TOKENS)
    for operator, bag in TAGGED_LATTICE_BAGS.items():
        if operator in operators:
            tokens.update(bag)
    return tokens


#: v24 target-dialect gate: 'explicit' (default) targets the binary-prefix expression
#: exactly as today; 'tagged' targets the engine's TAGGED CANONICAL output (contract
#: A3) -- simplify run IN the tagged dialect per problem, np.pi/np.e staying symbolic.
TARGET_DIALECT_EXPLICIT = "explicit"
TARGET_DIALECT_TAGGED = "tagged"
TARGET_DIALECTS = (TARGET_DIALECT_EXPLICIT, TARGET_DIALECT_TAGGED)

_INDEXED_CONSTANT_PATTERN = re.compile(r"C_\d+$")


def _is_constant_placeholder(token: str) -> bool:
    return token == "<constant>" or bool(_INDEXED_CONSTANT_PATTERN.match(token))


def serialize_numeral_tokens(
    tokens: Sequence[str],
    numerals: "Sequence[str | None]",
) -> tuple[list[str], list[float], int]:
    """Spell the literal sites of a skeleton in the integer-fraction format (:mod:`flash_ansr.utils.numerals`).

    Parameters
    ----------
    tokens : Sequence[str]
        The skeleton; its literal sites are the ``<constant>`` / ``C_<i>`` placeholders.
    numerals : Sequence[str or None]
        One entry per placeholder, in order: the site's SimpliPy numeral string to spell, or ``None`` to keep
        the placeholder (a fittable literal).

    Returns
    -------
    tuple[list[str], list[float], int]
        ``(serialized_tokens, numeric_values, n_out_of_set)``. A numeral the format cannot spell exactly (an
        integer beyond +-100, a rational beyond the denominator or numerator range, a non-rational decimal)
        becomes ``<constant>``, a free parameter, and is counted in ``n_out_of_set``. ``numeric_values`` is
        NaN for every output token: no expression token carries a value on the numeric channel.

    Raises
    ------
    ValueError
        On a placeholder/numerals count mismatch.
    """
    from flash_ansr.utils.numerals import spell_numeral

    tokens = list(tokens)
    numerals = list(numerals)
    n_placeholders = sum(1 for token in tokens if _is_constant_placeholder(token))
    if n_placeholders != len(numerals):
        raise ValueError(
            f"Numeral count mismatch: {n_placeholders} placeholder(s) in {tokens!r} but {len(numerals)} numeral(s).")

    serialized: list[str] = []
    n_out_of_set = 0
    site = 0
    for token in tokens:
        if not _is_constant_placeholder(token):
            serialized.append(token)
            continue
        numeral = numerals[site]
        site += 1
        if numeral is None:
            serialized.append(MASKED_CONSTANT_TOKEN)
            continue
        spelled = spell_numeral(numeral)
        if spelled is None:
            n_out_of_set += 1
            serialized.append(MASKED_CONSTANT_TOKEN)
            continue
        serialized.extend(spelled)
    return serialized, [float("nan")] * len(serialized), n_out_of_set
