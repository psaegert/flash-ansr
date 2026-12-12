"""Prompt-prefix serialization shared across preprocessing and inference.

Promptable properties are BARE prefix elements the harness force-feeds and loss-masks
(``<complexity> <float> </complexity>``, ``<mask_all>``, ``<hypothesize>``) -- elements that
permute per instance. :meth:`PromptSerializer.serialize_prompt_prefix` emits the decoding
prefix in this form; :func:`apply_emission_flag` inserts the emission-format flags.
"""
import numbers
from collections.abc import Mapping
from typing import Any

import numpy as np

from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.preprocessing.schemas import PromptPrefix
from flash_ansr.utils.numerals import CONSTANTS_FORMAT as NUMERALS_FORMAT


def complexity_form(complexity: Any) -> tuple[str, tuple[float, ...]]:
    """Classify a requested complexity (owner 2026-12-05): a real is ``exact``; a ``(mu, sigma)`` pair or a mapping
    ``{"mean": mu, "std": sigma}`` is ``spread``; a mapping ``{"low": a, "high": b}`` with ``a <= b`` is ``bounds``.
    All values in simplipy complexity units. Raises ``TypeError`` for anything else."""
    if isinstance(complexity, Mapping):
        keys = set(complexity)
        if keys == {"low", "high"}:
            low, high = float(complexity["low"]), float(complexity["high"])
            if not low <= high:
                raise TypeError(f"complexity range needs low <= high, got {complexity!r}")
            return "bounds", (low, high)
        if keys == {"mean", "std"}:
            return "spread", (float(complexity["mean"]), float(complexity["std"]))
        raise TypeError(f"a complexity mapping must be {{'low', 'high'}} or {{'mean', 'std'}}, got {sorted(keys)}")
    if isinstance(complexity, (tuple, list)):
        if len(complexity) != 2 or not all(isinstance(v, numbers.Real) for v in complexity):
            raise TypeError(f"a complexity pair must be (mu, sigma) reals, got {complexity!r}")
        return "spread", (float(complexity[0]), float(complexity[1]))
    if isinstance(complexity, numbers.Real):
        return "exact", (float(complexity),)
    raise TypeError(f"complexity must be a real, (mu, sigma), {{'mean', 'std'}} or {{'low', 'high'}}, got {complexity!r}")


class PromptSerializer:
    """Serialize decoding prompt prefixes into token sequences consumable by the model."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer

    def serialize_prompt_prefix(self, *, complexity: float | int | tuple[float, float] | None = None) -> dict[str, Any]:
        """Serialize a decoding prompt prefix: ``<bos>``, an optional complexity block, ``<expression>``.

Training emits the complexity block BARE, as a prefix element -- ``<complexity>``,
        ``<float>`` carrying mu on the numeric channel, ``</complexity>`` -- never inside a
        ``<prompt>`` wrapper.

        Parameters
        ----------
        complexity : float or int or (float, float), optional
            Target complexity in **simplipy mu** (roughly 1e3-1e6, NOT a token count), or ``None``
            to omit the block. A pair ``(mu, sigma)`` states a mean and a spread, both in mu units,
            for models trained with ``complexity_block.spread``: the block then carries two
            ``<float>`` tokens, as those models were trained.

        Returns
        -------
        dict[str, Any]
            ``input_ids``, ``input_num``, ``prompt_mask``, ``prompt_metadata``, ``prompt_disabled``
            and ``missing_tokens``.

        Raises
        ------
        KeyError
            If a token emitted into ``input_ids`` is missing from the tokenizer vocabulary.
        """
        tokens: list[str] = ["<bos>"]
        numeric_values: list[float] = [np.nan]
        prompt_mask: list[bool] = [False]

        emit_complexity = False
        if complexity is not None and all(
                token in self.tokenizer for token in ("<complexity>", "<float>", "</complexity>")):
            emit_complexity = True
            form, values = complexity_form(complexity)
            if form == "bounds":
                if "<range>" not in self.tokenizer:
                    raise KeyError("a complexity range needs a model trained with the <range> token")
                tokens.extend(["<complexity>", "<range>", "<float>", "<float>", "</complexity>"])
                numeric_values.extend([np.nan, np.nan, values[0], values[1], np.nan])
                prompt_mask.extend([True] * 5)
            elif form == "spread":
                tokens.extend(["<complexity>", "<float>", "<float>", "</complexity>"])
                numeric_values.extend([np.nan, values[0], values[1], np.nan])
                prompt_mask.extend([True, True, True, True])
            else:
                tokens.extend(["<complexity>", "<float>", "</complexity>"])
                numeric_values.extend([np.nan, values[0], np.nan])
                prompt_mask.extend([True, True, True])

        missing_tokens: list[str] = []
        if "<bos>" not in self.tokenizer:
            missing_tokens.append("<bos>")
        if "<expression>" in self.tokenizer:
            tokens.append("<expression>")
            numeric_values.append(np.nan)
            prompt_mask.append(False)
        else:
            missing_tokens.append("<expression>")

        try:
            input_ids = [self.tokenizer[token] for token in tokens]
        except KeyError as exc:
            raise KeyError(
                f"Token '{exc.args[0]}' missing from tokenizer vocabulary while serializing "
                f"prompt prefix.") from exc

        return {
            "input_ids": input_ids,
            "input_num": numeric_values,
            "prompt_mask": prompt_mask,
            "prompt_metadata": {},
            "prompt_disabled": not emit_complexity,
            "missing_tokens": missing_tokens,
        }


class CapabilityUnavailable(ValueError):
    """A verb was asked for a trained capability this checkpoint's vocabulary lacks.

    Raised at CALL time, before the encoder runs -- a capability check that fires mid-decode
    has already cost the caller the expensive part of the request.
    """


#: Emission format -> the promptable flag that selects it. ``"constants"`` is the UNFLAGGED
#: default (90% of training instances): the model spells constants as ieee754 spans. The two
#: flags are harness-owned emission-format directives, force-fed at the training position
#: (immediately after ``<bos>``) and never sampled.
EMISSION_FLAGS: dict[str, str | None] = {
    "constants": None,
    "skeleton": "<mask_all>",
    "fittable": "<mask_fittable>",
}


def emission_flag_token(emission: str, tokenizer: Any) -> str | None:
    """The flag that selects ``emission`` for this vocabulary, or ``None`` when the format needs none.

    A vocabulary in the integer-fraction constants format (:mod:`flash_ansr.utils.numerals`) has ONE output
    format, the fittable one: every free parameter is ``<constant>`` and structural numbers are integer
    tokens, with no flag. It cannot spell a value, so ``'constants'`` and ``'skeleton'`` are refused.

    Raises
    ------
    ValueError
        If ``emission`` is not a known mode.
    CapabilityUnavailable
        If the vocabulary cannot produce ``emission``.
    """
    if emission not in EMISSION_FLAGS:
        raise ValueError(
            f"emission must be one of {sorted(EMISSION_FLAGS)}, got {emission!r}")
    if getattr(tokenizer, "constants_format", None) == NUMERALS_FORMAT:
        if emission != "fittable":
            raise CapabilityUnavailable(
                f"emission={emission!r} is not available: this checkpoint writes every free parameter as "
                f"<constant> and structural numbers as integer tokens ({NUMERALS_FORMAT!r}), its only output "
                f"format. Use emission='fittable'.")
        return None
    flag_token = EMISSION_FLAGS[emission]
    if flag_token is not None and flag_token not in tokenizer:
        raise CapabilityUnavailable(
            f"emission={emission!r} needs the {flag_token} token, which this checkpoint's "
            f"vocabulary does not contain. Only mixed-representation (v24) checkpoints carry "
            f"the promptable emission flags; use emission='constants'.")
    return flag_token


def apply_emission_flag(prefix: PromptPrefix, emission: str, tokenizer: Any) -> PromptPrefix:
    """Insert the emission-format flag for ``emission`` directly after ``<bos>``.

    This is the public form of the monkeypatch every published T16 number was produced
    through: the capability probes reached into ``_prepare_prompt_prefix`` on the instance
    because no public verb could set the flag. Position matters -- training put the flag
    immediately after ``<bos>``, so that is where it goes, with a NaN on the numeric channel
    like every other non-payload position.

    Parameters
    ----------
    prefix : PromptPrefix
        The prefix built for this call; returned unchanged for the unflagged default.
    emission : str
        One of :data:`EMISSION_FLAGS`.
    tokenizer : Any
        The model tokenizer, used to resolve the flag and to check it exists.

    Returns
    -------
    PromptPrefix
        A new prefix carrying the flag, or ``prefix`` itself when ``emission`` needs none.

    Raises
    ------
    ValueError
        If ``emission`` is not a known mode.
    CapabilityUnavailable
        If the flag is absent from the vocabulary.
    """
    flag_token = emission_flag_token(emission, tokenizer)
    if flag_token is None:
        return prefix

    flag_id = int(tokenizer[flag_token])
    return PromptPrefix(
        tokens=[prefix.tokens[0], flag_id] + list(prefix.tokens[1:]),
        numeric=[prefix.numeric[0], float("nan")] + list(prefix.numeric[1:]),
        mask=[True] + list(prefix.mask),
        metadata=prefix.metadata,
    )


def prepare_prompt_prefix(
        preprocessor: PromptSerializer | None,
        *,
        complexity: int | float | tuple[float, float] | None) -> PromptPrefix | None:
    """Serialize the prompt prefix into tokens usable by the transformer."""
    if preprocessor is None:
        return None

    serialized = preprocessor.serialize_prompt_prefix(complexity=complexity)

    tokens = list(serialized["input_ids"])
    numeric = [float(value) for value in serialized["input_num"]]
    mask = list(serialized["prompt_mask"])

    metadata_raw = serialized.get("prompt_metadata", {})
    if isinstance(metadata_raw, dict):
        metadata = {key: [list(term) for term in value] for key, value in metadata_raw.items()}
    else:
        metadata = {}

    return PromptPrefix(tokens=tokens, numeric=numeric, mask=mask, metadata=metadata)
