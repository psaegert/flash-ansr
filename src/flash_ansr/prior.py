"""Candidates from the training prior: the generative catalog a model trained on, serialized the
way the model emits expressions, so refinement and ranking run on them unchanged.

The control for "what is the posterior worth". ``method: prior_sampling`` swaps the decoder for
draws from the catalog (``catalog_train.yaml`` beside the checkpoint by default) and leaves every
later stage -- fittable-constant refinement, the ranking, the candidate ledger -- exactly as it is
for a decoded beam. A draw goes through the training stream's own steps: positional literal
masking, the fittable-slot policy, the structural literals spelled as integer and fraction tokens, and
the tokenizer, so a prior candidate is what the target for that draw would have been. The data never
reaches the sampler; it reaches the refiner, which fits the constants, and the ranking, which
scores the fits: "propose from the prior, fit to the data".

``decontaminate=True`` (the default) draws from the distribution the model was trained on, with
the benchmark holdout applied; ``False`` draws from the bare prior, which can propose a benchmark
law's own family. With ``n_variables`` (the problem's input columns; ``match_variables`` in the
generation config) a draw is conditioned on the one thing every regressor is told, the number of
inputs: draws with more distinct variables than columns are rejected, and the others are relabeled
onto a uniformly random injection into the columns -- the prior is exchangeable over variable
names, so this is the conditional draw, not a new prior. Without it the raw prior over the
catalog's full variable set is proposed as is.
"""
from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
from symbolic_data import NoValidSampleFoundError
from symbolic_data.generative import GenerativeCatalog, build_catalog
from symbolic_data.token_ops import substitute_constants

from flash_ansr.data.holdout_family import check_holdout_family
from flash_ansr.data.serialization import serialize_numeral_tokens
from flash_ansr.utils.paths import substitute_root_path
from flash_ansr.utils.skeleton import (NonFiniteExpressionError, fittable_slots, literal_numerals,
                                       mask_literals_positional)

CATALOG_FILENAME = "catalog_train.yaml"
"""The training prior's spec, shipped beside ``model.yaml`` in a model bundle."""


def wraps_expressions(tokenizer: Any) -> bool:
    """Whether the vocabulary delimits an expression with ``<expression>`` ... ``</expression>``."""
    vocab = getattr(tokenizer, "token2idx", {})
    return "<expression>" in vocab and "</expression>" in vocab


def encode_candidate(expression: list[str], *, engine: Any, tokenizer: Any,
                     wrap: bool) -> tuple[list[int], list[str]] | None:
    """A concrete expression (prefix tokens, literals spelled) as a candidate beam: ``(token ids, masked
    expression)``, or ``None`` when it cannot be one (a non-finite literal, a slot/value mismatch, a token
    the vocabulary cannot spell).

    The model's output format, through the training stream's own steps: positional literal masking, the
    per-site decision of :func:`flash_ansr.data.streaming.target_numerals` in the vocabulary's constants format,
    the tokenizer. A structural literal (pow exponent, rootn index) is spelled as its value; a fittable literal
    becomes the model's ``<constant>`` placeholder, or in the exact format its value where SimpliPy keeps it exact
    (read in SimpliPy's default mode). ``np.pi`` and ``np.e`` stay symbols, as in a training target.

    The expression is encoded as given: no change of dialect or canonical form. For a model trained on the tagged
    dialect, pass the target form it was trained on (``symbolic_data.token_ops.tagged_canonical(engine, prefix,
    mode=...)`` in the catalog's simplify mode); binary-prefix operators are not in its vocabulary."""
    from flash_ansr.data.streaming import target_numerals
    from flash_ansr.utils.numerals import CONSTANTS_FORMAT

    constants_format = getattr(tokenizer, "constants_format", None) or CONSTANTS_FORMAT
    try:
        # np.pi / np.e are not literal sites of a target (write_target): fittable_slots skips them, so the
        # values and numerals must skip them too, or a ground constant misaligns the slots
        masked, values = mask_literals_positional(engine, expression, keep_specials=True)
        placeheld = fittable_slots(engine, expression)
    except NonFiniteExpressionError:
        return None
    if len(placeheld) != len(values) or any(not math.isfinite(v) for v in values):
        return None
    site_numerals = literal_numerals(engine, expression, keep_specials=True)
    if len(site_numerals) != len(values):
        return None
    try:
        spelled = target_numerals(engine, expression, site_numerals, values, constants_format)
    except ValueError:
        return None
    tokens, _numeric, _n_out_of_set = serialize_numeral_tokens(masked, spelled, constants_format)
    body = ["<expression>", *tokens, "</expression>"] if wrap else tokens
    try:
        ids = tokenizer.encode(body, oov="raise")
    except KeyError:
        return None
    return [int(i) for i in ids], list(masked)


def resolve_prior_catalog(catalog: Any, model_directory: str | None) -> Any:
    """The catalog spec ``prior_sampling`` draws from: the config's ``catalog`` (a path, a
    ``name[@version]`` ref, or an inline mapping), else ``catalog_train.yaml`` beside the model."""
    if catalog is None:
        if not model_directory:
            raise ValueError(
                "prior_sampling needs the training prior: pass catalog=<path or spec> in the generation "
                f"config, or load the model from a directory that carries {CATALOG_FILENAME}")
        path = os.path.join(substitute_root_path(str(model_directory)), CATALOG_FILENAME)
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"prior_sampling: {path} is missing; the model bundle carries no training prior. "
                "Pass catalog=<path or spec> in the generation config.")
        return path
    if isinstance(catalog, str):
        return substitute_root_path(catalog)
    return catalog


class PriorSampler:
    """Draw candidate expressions from a generative catalog as token-id beams.

    Parameters
    ----------
    catalog : str | Mapping | Catalog
        The training prior: a spec path, a catalog ref, an inline mapping with a ``type`` key, or
        a built generative catalog.
    engine : SimpliPyEngine
        The model's engine (literal sites, the fittable policy, validity).
    tokenizer : Tokenizer
        The model's tokenizer; a draw the vocabulary cannot spell (a variable beyond the model's
        range) is discarded.
    decontaminate : bool
        Apply the catalog's holdout to every draw (the training distribution) or not (the bare prior).
    seed : int, optional
        Seed of the draw stream; ``None`` is fresh entropy.
    """

    def __init__(self, catalog: Any, *, engine: Any, tokenizer: Any, decontaminate: bool = True,
                 seed: int | None = None) -> None:
        built = build_catalog(catalog)
        if not isinstance(built, GenerativeCatalog):
            raise TypeError(
                f"prior_sampling needs a generative catalog (one with a sampler, e.g. type: lample_charton); "
                f"got {type(built).__name__}")
        # The prior is the training distribution only under the holdout key the config names.
        check_holdout_family(catalog, built, where="prior_sampling")
        self.catalog = built
        self.engine = engine
        self.tokenizer = tokenizer
        self.decontaminate = bool(decontaminate)
        self.rng = np.random.default_rng(seed)
        self._wrap = wraps_expressions(tokenizer)
        self.n_attempts = 0
        self.n_discarded = 0

    def _relabel(self, expression: list[str], n_variables: int) -> list[str] | None:
        """Map the draw's distinct variables onto a random injection into ``x1..x<n_variables>``;
        ``None`` when the draw uses more variables than the problem has columns."""
        seen: list[str] = []
        for token in expression:
            if token.startswith("x") and token[1:].isdigit() and token not in seen:
                seen.append(token)
        if len(seen) > n_variables:
            return None
        targets = self.rng.choice(n_variables, size=len(seen), replace=False)
        mapping = {old: f"x{int(new) + 1}" for old, new in zip(seen, targets)}
        return [mapping.get(token, token) for token in expression]

    def reseed(self, seed: int | None) -> None:
        """Restart the draw stream from ``seed`` (``fit(seed=)``)."""
        self.rng = np.random.default_rng(seed)

    def draw_one(self, n_variables: int | None = None) -> tuple[list[int], list[str]] | None:
        """One prior candidate as ``(token ids, masked expression)``, or ``None`` for an unusable draw."""
        self.n_attempts += 1
        try:
            skeleton, _code, constants = self.catalog.sample_skeleton(
                new=True, decontaminate=self.decontaminate, rng=self.rng)
        except NoValidSampleFoundError:
            self.n_discarded += 1
            return None
        expression = substitute_constants(list(skeleton), values=list(constants), inplace=False)
        if n_variables is not None:
            relabeled = self._relabel(expression, int(n_variables))
            if relabeled is None:
                self.n_discarded += 1
                return None
            expression = relabeled
        encoded = encode_candidate(expression, engine=self.engine, tokenizer=self.tokenizer, wrap=self._wrap)
        if encoded is None:
            self.n_discarded += 1
        return encoded

    def draw(self, draws: int, *, unique: bool = True, valid_only: bool = True,
             max_tries: int | None = None, n_variables: int | None = None,
             ) -> tuple[list[list[int]], list[float], list[bool], list[float]]:
        """``draws`` candidates in the ``generate`` contract: ``(beams, log_probs, completed, rewards)``.

        A prior draw carries no log-probability (``nan``); ``unique`` keys on the token ids, so two
        draws that differ only in a spelled literal are two candidates. ``n_variables`` conditions
        the draws on the problem's input count (see the module docstring). ``max_tries`` bounds the
        attempts (default: 32 per requested candidate, at least 256, since a low-dimensional problem
        rejects most raw draws).
        """
        target = int(draws)
        budget = int(max_tries) if max_tries is not None else max(256, 32 * target)
        beams: list[list[int]] = []
        seen: set[tuple[int, ...]] = set()
        attempts = 0
        while len(beams) < target and attempts < budget:
            attempts += 1
            drawn = self.draw_one(n_variables)
            if drawn is None:
                continue
            ids, masked = drawn
            if valid_only and not self.engine.is_valid(masked):
                self.n_discarded += 1
                continue
            key = tuple(ids)
            if unique:
                if key in seen:
                    continue
                seen.add(key)
            beams.append(ids)
        n = len(beams)
        return beams, [float("nan")] * n, [True] * n, [float("nan")] * n


__all__ = ["CATALOG_FILENAME", "PriorSampler", "encode_candidate", "resolve_prior_catalog", "wraps_expressions"]
