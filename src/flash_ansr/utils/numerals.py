"""The constants formats: how a target spells its numbers.

Two formats, told apart by their vocabulary (:func:`vocabulary_format`).

**The integer-fraction format** (``uint_frac_masked``): structural numbers as integer tokens, free parameters
masked.

Under this format the decoder never writes a constant's value. Each literal site of the target is one of:

* a FITTABLE literal (SimpliPy's ``masking.mask_fittable`` masks it: coefficients, additive constants,
  bessely/besselk orders, mod divisors) -> ``<constant>``, fitted after decoding;
* a STRUCTURAL integer ``n`` with ``0 <= n <= 100`` (a pow exponent, a rootn index, a besselj/besseli
  order) -> the one token ``<n>``;
* a STRUCTURAL rational ``p/q`` in lowest terms with ``2 <= q <= 100`` and ``1 <= p <= 100`` -> the three
  tokens ``<frac> <p> <q>``;
* any other structural number -> ``<constant>``: a number with no exact short spelling is a parameter to fit.

The vocabulary has no negative numbers because a SimpliPy (>= 0.16) canonical form has no negative structural
number. A negative exponent or root index is written as the reciprocal of the positive one (``x1^-2`` is
``<mul> <div> pow x1 2 </mul>``), and a negative Bessel order folds by symmetry (``besselj -1 x1`` is
``neg besselj 1 x1``). The negative numbers a canonical form keeps are fittable (the
``-2`` of ``exp(-2 x1)``), so they are ``<constant>``. A negative structural number would be spelled
``<constant>``, like any other number outside the set.

``np.pi`` and ``np.e`` are symbolic tokens of their own and never literal sites.

A number is spelled from SimpliPy's NUMERAL STRING, never from its float: SimpliPy >= 0.16 writes an exact
rational as one token (``3/2``, ``1/1.01``), and ``Fraction`` reads that string exactly, so ``1/3`` is
recognized as one third while the float ``0.3333333333333333`` is not. The inverse writes the numeral SimpliPy
reads back: ``"3"``, ``"3/2"``.

There are no IEEE byte tokens in this format, and a sequence holds no predicted number outside these spellings.

**The exact format** (``uint_frac_exact``): numbers that are exact in the law are written as their values.

* A STRUCTURAL number is written as its value, at any size.
* A FITTABLE number is written as its value iff SimpliPy keeps it exact at its digit budget: its own
  ``number_form(value, digits=3)`` at the site's place is ``'exact'`` (:func:`number_form`). ``1/2``, ``20``,
  ``22.3`` and ``1e23`` are values; ``3.9367``, ``4096`` and ``81/256`` are ``<constant>``. A number SimpliPy
  writes with pi factored out (``'pi'``) stays ``<constant>`` and is counted by the stream.
* Integers up to 100 are their tokens. Above, an integer is its first two digits as one token, then one digit token
  per further digit (``101`` is ``<10> _1``). From ``10**6`` on, where SimpliPy switches to an exponent too, it is
  ``m <e> k``, ``m`` its digits without trailing zeros and ``k`` their count (``10**23`` is ``<1> <e> <23>``).
* A rational is ``<frac> p q`` in lowest terms, ``p`` and ``q`` written as integers (``81/256`` is
  ``<frac> <81> <25> _6``, ``0.001`` is ``<frac> <1> <10> _0 _0``).
* A negative value is the grammar's ``neg`` and its magnitude (``-4/3`` is ``neg <frac> <4> <3>``).

Both formats read through one reader (:func:`realize_numbers`): an integer-fraction vocabulary has no digit or
``<e>`` token, so its numbers read as before.
"""
from fractions import Fraction
from math import gcd, isfinite
from typing import Any, Container, Sequence

#: The constants format this module serves, declared by ``constants_format`` in tokenizer.yaml.
CONSTANTS_FORMAT = "uint_frac_masked"

#: The integer range the vocabulary spells, inclusive at both ends.
INTEGER_MIN = 0
INTEGER_MAX = 100

#: The largest denominator a fraction may have; the smallest is 2 (a denominator of 1 is an integer).
MAX_DENOMINATOR = 100

#: Integer tokens in value order: ``INTEGER_TOKENS[0] == '<0>'``, ``INTEGER_TOKENS[100] == '<100>'``.
INTEGER_TOKENS = tuple(f"<{value}>" for value in range(INTEGER_MIN, INTEGER_MAX + 1))

#: Opens a fraction: ``<frac> <p> <q>``.
FRACTION_TOKEN = "<frac>"

#: Every token this format adds to a vocabulary.
NUMERAL_SPECIAL_TOKENS = (*INTEGER_TOKENS, FRACTION_TOKEN)

#: Token -> integer value.
INTEGER_VALUES = {token: value for value, token in zip(range(INTEGER_MIN, INTEGER_MAX + 1), INTEGER_TOKENS)}

#: The exact format this module also serves, declared by ``constants_format`` in tokenizer.yaml: every structural
#: number and every fittable number SimpliPy keeps exact is written as its value, at any size.
EXACT_FORMAT = "uint_frac_exact"

#: Continuation digits: an integer above ``INTEGER_MAX`` is its first two digits as one token, then one per digit.
DIGIT_TOKENS = tuple(f"_{digit}" for digit in range(10))

#: Token -> digit.
DIGIT_VALUES = {token: digit for digit, token in enumerate(DIGIT_TOKENS)}

#: ``m <e> k`` is the integer ``m * 10**k``; written from ``EXPONENT_SWITCH`` on, where SimpliPy switches too.
EXPONENT_TOKEN = "<e>"

#: The smallest integer the exact format writes as ``m <e> k``.
EXPONENT_SWITCH = 10 ** 6

#: The largest ``k`` of ``m <e> k`` that is read: above any power of ten a float64 numeral needs (a 17-digit
#: subnormal such as ``4.9406564584124654e-324`` needs ``10**340``).
MAX_POWER = 400

#: The grammar's negation, which writes a negative value: ``-2`` is ``neg <2>``.
NEG_TOKEN = "neg"

#: SimpliPy's digit budget the exact format keeps a fittable number by (``number_form(..., digits=3)``).
DIGIT_BUDGET = 3

#: Every token the exact format adds to a vocabulary (``neg`` is an operator the vocabulary has anyway).
EXACT_SPECIAL_TOKENS = (*NUMERAL_SPECIAL_TOKENS, *DIGIT_TOKENS, EXPONENT_TOKEN)

#: The formats this module serves, with the tokens each needs.
FORMAT_TOKENS = {CONSTANTS_FORMAT: NUMERAL_SPECIAL_TOKENS, EXACT_FORMAT: EXACT_SPECIAL_TOKENS}


def integer_token(value: int) -> str:
    """The token of an integer in ``[INTEGER_MIN, INTEGER_MAX]``; ``ValueError`` outside it."""
    if not INTEGER_MIN <= value <= INTEGER_MAX:
        raise ValueError(f"{value} is outside the integer range [{INTEGER_MIN}, {INTEGER_MAX}]")
    return INTEGER_TOKENS[value - INTEGER_MIN]


def numeral_fraction(numeral: str) -> Fraction | None:
    """The exact value of a SimpliPy numeral string, or ``None`` when it is not a finite number.

    Reads integers (``"2"``, ``"-1"``), decimals (``"0.5"``, ``"2.0"``, ``"1e-3"``) and SimpliPy's one-token
    fractions (``"3/2"``, ``"-4/9"``, ``"1/1.01"``, whose denominator may be a terminating decimal). A decimal
    reads as the exact value of its spelling, which is what makes ``"0.5"`` one half and
    ``"0.3333333333333333"`` not one third.
    """
    text = str(numeral).strip()
    try:
        if "/" in text:
            numerator, _, denominator = text.partition("/")
            value = Fraction(numerator) / Fraction(denominator)
        else:
            value = Fraction(text)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    return value


def spell_value(value: Fraction) -> list[str] | None:
    """The token spelling of an exact value, or ``None`` when the format has no exact short spelling for it."""
    if value.denominator == 1:
        if INTEGER_MIN <= value.numerator <= INTEGER_MAX:
            return [integer_token(value.numerator)]
        return None
    if value.denominator <= MAX_DENOMINATOR and INTEGER_MIN <= value.numerator <= INTEGER_MAX:
        return [FRACTION_TOKEN, integer_token(value.numerator), integer_token(value.denominator)]
    return None


def spell_numeral(numeral: str) -> list[str] | None:
    """The token spelling of a SimpliPy numeral string, or ``None`` when it is out of the format's set.

    ``None`` means the caller writes ``<constant>``: the number becomes a free parameter.
    """
    value = numeral_fraction(numeral)
    if value is None:
        return None
    return spell_value(value)


def _read_plain(tokens: Sequence[str], start: int) -> tuple[int, int] | None:
    """One integer written plainly at ``tokens[start]``: ``(value, tokens consumed)``, or ``None``.

    An integer token alone, or (exact format) a two-digit token followed by one digit token per further digit. A
    continuation must follow a token from ``<10>`` to ``<99>`` and give a value above ``INTEGER_MAX``: ``<10> _0``
    is 100, which is written ``<100>``.
    """
    if start >= len(tokens) or tokens[start] not in INTEGER_VALUES:
        return None
    head = INTEGER_VALUES[tokens[start]]
    end = start + 1
    while end < len(tokens) and tokens[end] in DIGIT_VALUES:
        end += 1
    if end == start + 1:
        return head, 1
    if not 10 <= head <= 99:
        return None
    value = int(str(head) + "".join(str(DIGIT_VALUES[token]) for token in tokens[start + 1:end]))
    if value <= INTEGER_MAX:
        return None
    return value, end - start


def _read_integer(tokens: Sequence[str], start: int) -> tuple[int, int] | None:
    """One non-negative integer as either format writes it: ``(value, tokens consumed)``, or ``None``.

    Below ``EXPONENT_SWITCH`` an integer is written plainly; from it on as ``m <e> k`` (``m`` times ``10**k``), with
    ``m`` not divisible by 10 and both parts plain. Any other spelling is not one training writes.
    """
    read = _read_plain(tokens, start)
    if read is None:
        return None
    value, used = read
    if start + used < len(tokens) and tokens[start + used] == EXPONENT_TOKEN:
        power = _read_plain(tokens, start + used + 1)
        if power is None:
            return None
        k, used_k = power
        if k > MAX_POWER or value % 10 == 0 or value * 10 ** k < EXPONENT_SWITCH:
            return None
        return value * 10 ** k, used + 1 + used_k
    if value >= EXPONENT_SWITCH:
        return None
    return value, used


def read_number(tokens: Sequence[str], start: int) -> tuple[str, int] | None:
    """Read one spelled number at ``tokens[start]``: ``(numeral string, tokens consumed)``, or ``None``.

    An integer, or ``<frac> p q``: the fraction ``p/q`` in lowest terms with ``q >= 2`` (``gcd(p, q) == 1`` also
    rules out ``p == 0``). Each integer is read by the rules of :func:`spell_value_exact`; in the integer-fraction
    format, whose vocabulary has no digit or ``<e>`` token, that leaves the integer tokens alone, so a fraction
    there has ``p, q <= 100``. ``None`` when ``tokens[start]`` opens no number or the number is malformed:
    training writes only these forms, so anything else is not a number the model was taught to state.
    """
    if start >= len(tokens):
        return None
    head = tokens[start]
    if head in INTEGER_VALUES:
        integer = _read_integer(tokens, start)
        if integer is None:
            return None
        return str(integer[0]), integer[1]
    if head != FRACTION_TOKEN:
        return None
    numerator = _read_integer(tokens, start + 1)
    if numerator is None:
        return None
    denominator = _read_integer(tokens, start + 1 + numerator[1])
    if denominator is None:
        return None
    p, q = numerator[0], denominator[0]
    if q < 2 or gcd(p, q) != 1:
        return None
    return f"{p}/{q}", 1 + numerator[1] + denominator[1]


def realize_numbers(tokens: Sequence[str]) -> list[str] | None:
    """Rewrite every spelled number of ``tokens`` as the SimpliPy numeral it states; ``None`` if one is malformed.

    Every other token passes through unchanged, ``<constant>`` and ``neg`` included: a negative value written
    ``neg <2>`` reads as ``neg 2``. An integer token or ``<frac>`` that does not open a well-formed number, or a
    digit or ``<e>`` token that continues none, makes the whole sequence ``None``: it is not a candidate.
    """
    out: list[str] = []
    index = 0
    tokens = list(tokens)
    while index < len(tokens):
        token = tokens[index]
        if token in INTEGER_VALUES or token == FRACTION_TOKEN:
            read = read_number(tokens, index)
            if read is None:
                return None
            numeral, consumed = read
            out.append(numeral)
            index += consumed
            continue
        if token in DIGIT_VALUES or token == EXPONENT_TOKEN:
            return None
        out.append(token)
        index += 1
    return out


# ---- the exact format -----------------------------------------------------------------------------------------


def _plain_tokens(value: int) -> list[str]:
    """An integer's plain spelling: its token up to ``INTEGER_MAX``, else its first two digits as one token and one
    digit token per further digit (``101`` is ``<10> _1``, ``4096`` is ``<40> _9 _6``)."""
    if value <= INTEGER_MAX:
        return [integer_token(value)]
    digits = str(value)
    return [f"<{digits[:2]}>", *(DIGIT_TOKENS[int(digit)] for digit in digits[2:])]


def _integer_tokens(value: int) -> list[str] | None:
    """A non-negative integer's spelling: plain below ``EXPONENT_SWITCH``, else ``m <e> k`` with ``m`` its digits
    without trailing zeros and ``k`` their count (``10**23`` is ``<1> <e> <23>``). ``None`` for ``k > MAX_POWER``."""
    if value < EXPONENT_SWITCH:
        return _plain_tokens(value)
    digits = str(value)
    power = len(digits) - len(digits.rstrip("0"))
    if power > MAX_POWER:
        return None
    return [*_plain_tokens(value // 10 ** power), EXPONENT_TOKEN, *_plain_tokens(power)]


def spell_value_exact(value: Fraction) -> list[str] | None:
    """The exact format's spelling of an exact value: an integer, or ``<frac> p q`` in lowest terms, each integer
    by :func:`_integer_tokens`; a negative value is ``neg`` and the spelling of its magnitude. ``None`` only for a
    value beyond the power bound (``MAX_POWER``), which no float64 number reaches.

    ``-4/3`` is ``neg <frac> <4> <3>``, ``128`` is ``<12> _8``, ``0.0039`` is ``<frac> <39> <10> _0 _0 _0``.
    """
    magnitude = abs(value)
    if magnitude.denominator == 1:
        body = _integer_tokens(magnitude.numerator)
    else:
        numerator = _integer_tokens(magnitude.numerator)
        denominator = _integer_tokens(magnitude.denominator)
        body = None if numerator is None or denominator is None else [FRACTION_TOKEN, *numerator, *denominator]
    if body is None:
        return None
    return [NEG_TOKEN, *body] if value < 0 else body


def spell_numeral_exact(numeral: str) -> list[str] | None:
    """The exact format's spelling of a SimpliPy numeral string; ``None`` when it does not read as a number."""
    value = numeral_fraction(numeral)
    if value is None:
        return None
    return spell_value_exact(value)


def fraction_numeral(value: Fraction) -> str:
    """The numeral string of an exact value that :func:`numeral_fraction` reads back exactly: ``'3'``, ``'-4/3'``."""
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def spell(numeral: str, constants_format: str) -> list[str] | None:
    """The spelling of a SimpliPy numeral string in ``constants_format``; ``None`` writes ``<constant>``."""
    if constants_format == EXACT_FORMAT:
        return spell_numeral_exact(numeral)
    if constants_format == CONSTANTS_FORMAT:
        return spell_numeral(numeral)
    raise ValueError(f"unknown constants format {constants_format!r}; expected one of {sorted(FORMAT_TOKENS)}")


def vocabulary_format(vocabulary: Container[str]) -> str | None:
    """The constants format a vocabulary serves, read from its alphabet: the exact format where it has ``<e>``,
    the integer-fraction format where it has ``<frac>`` only, ``None`` where it has neither."""
    if FRACTION_TOKEN not in vocabulary:
        return None
    return EXACT_FORMAT if EXPONENT_TOKEN in vocabulary else CONSTANTS_FORMAT


# ---- which fittable numbers the exact format keeps --------------------------------------------------------------


def number_form_place(role: Any) -> str:
    """The place SimpliPy's ``number_form`` reads a number at, from the site's ``simplipy.masking.Role`` (or its
    value): ``'coefficient'`` for a coefficient, ``'exponent'`` for an exponent, ``'alone'`` for every other role."""
    name = getattr(role, "value", role)
    return name if name in ("coefficient", "exponent") else "alone"


def check_number_form(engine: Any) -> None:
    """Refuse a SimpliPy engine without ``number_form``, which the exact format's keep decision calls."""
    if not callable(getattr(engine, "number_form", None)):
        raise RuntimeError(
            f"the {EXACT_FORMAT!r} constants format keeps a fittable number by SimpliPyEngine.number_form, which "
            f"this SimpliPy ({getattr(engine, '__module__', '?')}) lacks. Install the SimpliPy this package pins.")


def number_form(engine: Any, value: Fraction, role: Any, mode: Any = None) -> str:
    """SimpliPy's own form for ``value`` at a site of ``role``, at the digit budget ``DIGIT_BUDGET``: ``'exact'``,
    ``'pi'``, ``'sum'`` or ``'float'``. The exact format writes a fittable number as its value iff this is
    ``'exact'``. ``mode`` is the mode the target was canonicalized in (``None``: SimpliPy's default)."""
    kwargs = {} if mode is None else {"mode": mode}
    return engine.number_form(value, digits=DIGIT_BUDGET, place=number_form_place(role), **kwargs)


def site_value(numeral: str, literal: float) -> Fraction | None:
    """The exact value a literal site holds: its numeral's value, re-valued by the power of two a change of units
    multiplied the literal by (``flash_ansr.data.units`` scales exactly, with ``ldexp``). ``None`` when the numeral
    does not read as a number.

    Raises ``ValueError`` when ``literal`` is not the numeral's value times a power of two: the label would then
    state a number the data does not follow.
    """
    stated = numeral_fraction(numeral)
    if stated is None:
        return None
    written = float(stated)
    if written == literal:
        return stated
    if written == 0 or literal == 0 or not (isfinite(written) and isfinite(literal)):
        raise ValueError(f"literal {literal!r} is not the numeral {numeral!r} re-valued by a power of two")
    ratio = Fraction(literal) / Fraction(written)
    if ratio < 0 or ratio.numerator & (ratio.numerator - 1) or ratio.denominator & (ratio.denominator - 1):
        raise ValueError(f"literal {literal!r} is not the numeral {numeral!r} re-valued by a power of two")
    return stated * ratio
