# Inference API

**Status:** the surface as of the integer-numeral models. The verbs, options and formats that earlier model
generations needed are listed under "Removed" at the end, with the release that serves those models.

## Division of labour

**srbf owns evaluation** — config, running, storing, analysing, reporting — for the traditional SR task: predict an
expression, fit its constants, score the fit. **flash-ansr owns the model and the harness.** srbf defines and serves
a config block; flash-ansr reads and interprets it.

This is why the surface is **one configurable fitting verb**: `fit` is what a benchmark drives from a served config.
The estimator's policy (sampler, refiner, ranking, compute) is fixed at construction by `FlashANSR.load`; a call
carries only the problem and the question.

## Principles

1. **One public verb per trained capability.** If the training data contains a task, the estimator exposes it; if it
   does not, the estimator refuses loudly.
2. **The harness owns the grammar at inference exactly as in training.** Prompt elements (the stated complexity) are
   force-fed and never sampled; the model owns the expression.
3. **Dialects and variable names resolve at the boundary.** Internally everything is the tagged canonical over
   `x1..xN`; outputs are rendered back through SimpliPy (explicit prefix or infix) and map back to the caller's
   variable names.
4. **A removed option is refused by name.** Passing a removed keyword or config key fails with a message that names
   it and the release to use, never silently.
5. **Nothing on the public surface is decorative.** A parameter that is documented as having an effect must have
   one. `allowed_terms` / `include_terms` / `exclude_terms` are withdrawn under this principle rather than
   implemented (below).

## The fitting verb

```python
ansr = FlashANSR.load(directory, generation_config=..., refine=..., ranking=..., compute=...)

result = ansr.fit(
    X, y,
    variable_names="auto",
    draws=None,               # the search budget; None -> the generation config's draws
    complexity=None,          # simplipy mu; see "The complexity option" below
    seed=None,
)
```

Every literal the model writes is either a typed structural number (an integer or a fraction, used as written) or a
`<constant>` placeholder that the refiner fits. `Candidate.constants` holds the fitted values.

## Outlier scores

`FlashANSR._score_outliers(X, y)` returns **raw per-point probabilities** from the outlier head: one deterministic
forward through a sigmoid head, not a sampled decode. There is no operating-point argument and no calibration table.
Two caveats belong with any number it produces: the head reads the data-set encoder only, so scores condition on
`(X, y)` and never on any expression; and it was trained with at most ~10 % contamination.

## The complexity option

`complexity` is in **simplipy μ**, the unit `simplipy_engine.complexity(skeleton)` returns (roughly 1e3-1e6, not a
token count). It is emitted as the trained bare `<complexity>` block on the μ scale, and `Candidate.mu` reports the
same unit, so a value round-trips from a result into a prompt.

## Withdrawn

`allowed_terms`, `include_terms` and `exclude_terms` are removed from the public surface. They were documented as
constraining generation, emitted tokens no current model was trained on, and had no decode-time enforcement. Under
principle 5 they had to be implemented or withdrawn, and they were withdrawn. The training-side machinery behind
them — the `<prompt>` wrapper, the term sampling, the `prompt_metadata` side channel — is removed too. The one
promptable property is the bare `<complexity>` block, which the harness force-feeds and loss-masks.

## The unconditioned mode

A model trained with `condition_dropout` has a learned `null_memory` that replaces the encoder's memory. It is a
sampling policy, not a per-call knob: `SoftmaxSamplingConfig(guidance_weight=0.0)` proposes candidates from the
model's prior over expressions, which are then refined and scored against the data as usual. On a model without
`optional_condition`, a guidance weight is refused.

## Removed

These belonged to earlier model generations. Models of that era run on **flash-ansr 0.19.1 with simplipy 0.14.8**.

- **`predict_constants`, `predict_y`, `predict_complexity`**, and the value distributions they returned.
- **The `emission` option** and the mask modes it selected (`<mask_all>`, `<mask_fittable>`).
- **The IEEE-754 constants format** (`constants_format: ieee754_bytes_f64`, `<ieee754>` spans of `<b00>`..`<bff>`
  byte tokens). A checkpoint whose vocabulary carries `<ieee754>` is refused at load, naming the token.
- **`constrain_ieee754`**, the decode-time grammar over `<ieee754>` spans.
- **The explicit target dialect** (`target_dialect: explicit` in a dataset config). Models write the tagged canonical
  form; results still render in prefix and infix notation.
- **A hypothesized complexity** (`<hypothesize>`); the stated complexity stays.
- **The training stream's `predict_y`, residual, mask and noise blocks.**
- **`compute.fused_qk_norm`**: no released model has QK-norm layers.
