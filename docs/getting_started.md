# Getting Started

Requires Python >= 3.12.

```bash
pip install flash-ansr
```

This also pulls in `symbolic-data` and `simplipy` automatically, so no manual sequencing is needed. Check the installed version with `flash_ansr.__version__`.

## Download a checkpoint

> **The published models need flash-ansr 0.19.1.** The v25.0-T8 models were trained with SimpliPy 0.14's rules.
> flash-ansr 0.20 uses SimpliPy 0.15, which does not load them, so `FlashANSR.load` stops with an error that names
> this install. To run them, install
>
> ```sh
> pip install "flash-ansr==0.19.1" "simplipy==0.14.8"
> ```
>
> and the examples below run unchanged. Models for flash-ansr 0.20 are coming soon.

```bash
flash_ansr install psaegert/flash-ansr-v25.0-T8-20M
```
The reference checkpoint for this release is [`psaegert/flash-ansr-v25.0-T8-20M`](https://huggingface.co/psaegert/flash-ansr-v25.0-T8-20M) (23.7M parameters, trained with [`configs/v25.0-T8-20M`](https://github.com/psaegert/flash-ansr/tree/v0.19.1/configs/v25.0-T8-20M) at v0.19.1). The same series has a [3M](https://huggingface.co/psaegert/flash-ansr-v25.0-T8-3M) checkpoint for CPU-bound use and a [120M](https://huggingface.co/psaegert/flash-ansr-v25.0-T8-120M) checkpoint for a GPU; all three run every example on this page unchanged with flash-ansr 0.19.1 (see above).
By default models are cached under `./models/` relative to the package root and can be uninstalled with `flash_ansr remove <repo>`.
Models can also be managed with the Python API via `flash_ansr.model.manage.install_model` and `flash_ansr.model.manage.remove_model`, and `flash_ansr.get_path('models', repo)` resolves the cached directory.

`FlashANSR.load` requires a checkpoint whose vocabulary is in one of two constants formats:

- `uint_frac_masked`: `<constant>` for every free parameter, the integer tokens `<0>`..`<100>` and `<frac>` for the structural numbers (a fraction is `<frac> <p> <q>`).
- `uint_frac_exact`: every structural number, and every free parameter that SimpliPy keeps exact at a digit budget of 3 (its `number_form`, e.g. `1/2`, `20`, `22.3`, `1e23`), is written as its value; any other free parameter is `<constant>`. Integers above 100 continue with the digit tokens `_0`..`_9` (`101` is `<10> _1`), integers from `10^6` on end in `<e> k` (`10^23` is `<1> <e> <23>`), and a negative value is the operator `neg` before its magnitude (`-4/3` is `neg <frac> <4> <3>`).

The format is read from the vocabulary (`Tokenizer.constants_format`). A vocabulary of the earlier IEEE-754 constants format, which carries `<ieee754>`, is refused at load with a message naming that token; T8-era models run on flash-ansr 0.19.1 with simplipy 0.14.8.

## Minimal inference Example
```python
import torch
from flash_ansr import FlashANSR, SoftmaxSamplingConfig, get_path

device = "cuda" if torch.cuda.is_available() else "cpu"

# The estimator's POLICY, fixed at construction: the sampler, the refiner, the ranking, the compute.
model = FlashANSR.load(
  directory=get_path("models", "psaegert/flash-ansr-v25.0-T8-20M"),
  generation_config=SoftmaxSamplingConfig(draws=1024),   # the search budget: expressions drawn per problem
  refine={"n_restarts": 8},                              # RefineConfig: the constant optimizer (defaults shown)
  ranking="mdl",                                         # the two-part code: (n/2) log2 FVU + description length in bits (default)
  compute={"device": device, "workers": None},           # ComputeConfig: device and refiner workers (None = every core the process may run on)
)

# Define data
X = ...
y = ...

# One call: draw candidates, fit their constants, rank them. Everything that changes with the
# PROBLEM is an argument here: the budget for this call, a seed, a complexity hint, the names.
result = model.fit(X, y, draws=None, seed=None, complexity=None, on_empty="return", verbose=True)

print(result.best.expression_infix)   # the answer
print(model.get_expression())         # the same, read back from the estimator
y_pred = model.predict(X)             # evaluate the answer on new data
```

`on_empty="return"` (the default) hands back an empty result with its ledger when no candidate fitted, so a caller can see why; `on_empty="raise"` raises `ConvergenceError` instead. A single candidate whose refinement fails is never an error: it is a `FIT_FAILED` row of the ledger.

## The result
`fit` returns a `FitResult` and keeps it as `model.result_`; `predict`, `get_expression` and `results` are views of it. The result is plain data (no model objects inside), so it pickles and travels:

```python
result = model.fit(X, y)

# Best refined candidate (or None if nothing fitted)
best = result.best
print(best.expression_infix)   # human-readable prediction
print(best.fvu, best.score, best.log_prob, best.constants)

# All refined survivors, score-sorted (best first)
for candidate in result.candidates:
    print(candidate.score, candidate.expression_infix)

# Evaluate and render any candidate by rank
y3 = result.predict(X, rank=3)
print(result.get_expression(rank=3, precision=3))

# The full candidate ledger: the generation pool joined with the refined survivors,
# each classified FIT_OK / FIT_FAILED / INVALID
ledger = result.ledger
print(len(ledger))                       # total candidates considered
print(ledger.fit_status, ledger.fvu)     # per-candidate columns

# Timing of the two phases
print(result.generation_time, result.refinement_time)

# A tabular view of the refined survivors (one row per candidate in result.candidates)
df = result.to_dataframe()

# Another ranking, no refit: a NEW result, this one untouched
weighted = result.rerank("weighted", weights={"n_nodes": 0.05})

# Persist and restore (the engine makes a loaded result evaluable again)
result.save("result.pkl")
from flash_ansr import FitResult
again = FitResult.load("result.pkl", engine=model.simplipy_engine)
```

A `Candidate` carries `expression` (the candidate as the model stated it, refined sites as `<constant>`), `slots` (the positions the refiner fitted), `expression_prefix`, `expression_infix`, `skeleton_prefix`, `constants` (refined), `constants_emitted` (as predicted by the model), `score`, `log_prob`, `fvu`, `n_nodes`, `mu` (simplipy complexity of the skeleton), `mdl` (description length of the refined expression, in milli-bits), `constant_count`, `pruned_variant`, `pareto_rank`, `rank`, and the provenance of a constant-ladder or typed-span variant (`spelling`, `typed_frozen`, `typed_thaw`). The `FIT_OK` / `FIT_FAILED` / `INVALID` codes live in `flash_ansr.inference`.

## Which spelling each ranking metric reads

A refined candidate has two spellings. The **emitted** expression is what the model wrote, each refined site a
`<constant>` (`Candidate.expression`). The **realized** expression has the fitted constants substituted.

| metric (info only) | read on (info only) | what it counts (info only) |
|---|---|---|
| `fvu` | realized | the fit; with missing values, the two-part code over every row (below) |
| `mdl` | realized | the description length, `engine.complexity(realized, certified=True, mode=Mode.strict)`, in milli-bits (a ranking reads bits) |
| `n_nodes` | emitted | the expression's tokens |
| `n_constant_placeholders` | emitted | its `<constant>` sites |
| `n_typed_literals` | emitted | its other numerals: the integers and fractions written as structure |
| `n_constants` | emitted | all of its constant tokens (`constant_count`) |
| `neg_log_prob` | emitted | the model's log-probability of the draw, negated |

The two spellings answer different questions. The price measures the law the fit found: the certified price
simplifies first, so `tanh(x)^c1 / tanh(x)^c2` fitted to `c1 = c2` is priced as what it collapses to. The counts
measure what the model wrote. A ranking mixes the two only as its mode says.

The price writes `certified=` and `mode=` out at the call and never inherits the engine's defaults, so a change of
default cannot change a price. A realized expression that still holds a `<constant>` (fewer fitted values than sites)
is not priced: its `mdl` is `None`, and the scorer decides what a missing price means.

## Missing values

A model trained with missing values (`trained_with_missing_values: true` in its model.yaml, which the trainer
writes) accepts NaN in `X` as a missing value; any other model refuses it. The encoder is shown the value as absent. Each candidate's constants are fitted on the rows where y and the variables it reads are present;
its `n_rows` counts them, `coverage` is their share of the rows with a finite y, and its `fvu` is taken on them.

The ranking does not compare FVUs taken on different rows. It codes every row with a finite y once: a candidate's
own rows under its residual variance, and each row it cannot predict under the variance of y, which is what that
row would cost a constant. The fit term of the score is therefore `coverage * log10(fvu_all)`, where `fvu_all` is
the candidate's residual mean square over the variance of y on all rows. Read `fvu` together with `coverage`: a
candidate with a lower `fvu` on fewer rows can rank below one that predicts more of them. On complete data,
`coverage` is 1 and the score is the usual one.

`predict` returns NaN for a row that misses a variable the expression reads. Rows without y are dropped. For any
other model, `X` must be finite.

## The generation alone
`model.generate(X, y, draws=..., seed=...)` runs only the first phase and returns a `Generation`: the raw draws as token ids with their log-likelihoods, the encoder memory and the prompt they continued. It writes nothing to the estimator.

Find more details in the [API Reference](api.md).


## Evaluation
Evaluation, baseline comparisons, and benchmarking live in the standalone `srbf` (Symbolic Regression Benchmark Framework) package.

```bash
pip install srbf
```

See the [srbf repository](https://github.com/psaegert/srbf) for usage.

## Next steps
- See [Concepts & Architecture](concepts.md) for how the pieces fit together.
- For training your own checkpoints, jump to [Training](training.md).
- For baseline comparisons and sweeps, see the [srbf repository](https://github.com/psaegert/srbf).

## The prior baseline: candidates from the training prior

How much is the trained decoder worth? Swap it for the prior it was trained on and keep everything
else: the same constant refinement, the same MDL ranking, the same candidate ledger.

```python
from flash_ansr import FlashANSR, PriorSamplingConfig

prior = FlashANSR.load(
  directory=get_path("models", "psaegert/flash-ansr-v25.0-T8-20M"),   # catalog_train.yaml beside the checkpoint is the prior
  generation_config=PriorSamplingConfig(draws=1024),
  ranking="mdl",
)
result = prior.fit(X, y, seed=0)             # no GPU needed: the sampler and the refiner are CPU work
```

The draws are conditioned on one thing every regressor is told, the number of input columns
(`match_variables=True`: a draw is relabeled onto the columns, a wider draw is rejected); pass
`match_variables=False` for the raw prior over the catalog's whole variable set, `decontaminate=False`
for the bare prior without the benchmark holdout, and `catalog=` for a prior other than the
checkpoint's own. A prior candidate carries no log-probability, so the ranking must not weight it
(the default `mdl` ranking does not). The other control is the model's own unconditioned decode,
`SoftmaxSamplingConfig(draws=1024, guidance_weight=0.0)`: the learned null memory replaces the
encoder's, so the decoder proposes from its learned prior and the refiner still fits the data.

## The oracle: the ground truth as the only candidate

The ceiling of the fitting stage: hand the refiner the true expression and see how often fitting alone
recovers the law. `OracleConfig(expression=...)` takes the ground truth in prefix notation with its
literals spelled, over the columns as `x1..xN`; it becomes one candidate in the model's own emission
format (a fittable literal is a `<constant>` the refiner fits, a pow exponent or root index stays
spelled, `np.pi` and `np.e` stay symbols), and refinement and ranking run on it unchanged. Its budget is the
refiner's restarts. The expression is encoded as given: for a model trained on the tagged dialect, pass the ground
truth in its tagged canonical form, `symbolic_data.token_ops.tagged_canonical(engine, prefix, mode=...)` in the
catalog's simplify mode, since binary-prefix operators are not in that model's vocabulary.

```python
from flash_ansr import FlashANSR, OracleConfig

oracle = FlashANSR.load(
  directory=get_path("models", "psaegert/flash-ansr-v25.0-T8-3M"),   # only the tokenizer and the engine are used
  generation_config=OracleConfig(expression=["+", "*", "2.5", "pow", "x1", "2", "sin", "x2"]),
  refine={"n_restarts": 8},
)
result = oracle.fit(X, y)                  # a harness sets a new OracleConfig for every problem
```
