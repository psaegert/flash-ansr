"""The unsigned integer-fraction constants format: structural numbers as integer tokens, free parameters masked.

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
"""
from fractions import Fraction
from math import gcd
from typing import Sequence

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


def read_number(tokens: Sequence[str], start: int) -> tuple[str, int] | None:
    """Read one spelled number at ``tokens[start]``: ``(numeral string, tokens consumed)``, or ``None``.

    ``None`` when ``tokens[start]`` opens no number, or when a fraction is malformed: ``<frac>`` must be
    followed by two integer tokens ``p q`` with ``2 <= q <= MAX_DENOMINATOR`` and ``gcd(p, q) == 1`` (lowest
    terms; this also rules out ``p == 0``). Training writes only that form, so anything else is not a number
    the model was taught to state.
    """
    if start >= len(tokens):
        return None
    head = tokens[start]
    if head in INTEGER_VALUES:
        return str(INTEGER_VALUES[head]), 1
    if head != FRACTION_TOKEN or start + 2 >= len(tokens):
        return None
    p_token, q_token = tokens[start + 1], tokens[start + 2]
    if p_token not in INTEGER_VALUES or q_token not in INTEGER_VALUES:
        return None
    p, q = INTEGER_VALUES[p_token], INTEGER_VALUES[q_token]
    if not 2 <= q <= MAX_DENOMINATOR or gcd(p, q) != 1:
        return None
    return f"{p}/{q}", 3


def realize_numbers(tokens: Sequence[str]) -> list[str] | None:
    """Rewrite every spelled number of ``tokens`` as the SimpliPy numeral it states; ``None`` if one is malformed.

    Every other token passes through unchanged, ``<constant>`` included. A lone integer token or a ``<frac>``
    that does not open a well-formed fraction makes the whole sequence ``None``: it is not a candidate.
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
        out.append(token)
        index += 1
    return out
