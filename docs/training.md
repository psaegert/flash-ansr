# Training

## Prerequisites
- Install flash-ansr: `pip install flash-ansr`

## Data and configs
- Training consumes procedurally generated problems (expression skeletons + their support points) streamed from a [symbolic-data](https://github.com/psaegert/symbolic-data) **catalog** via a **`ProblemSource`**. flash-ansr no longer ships a data CLI or its own data classes; the catalog/source API lives in `symbolic_data` (a flash-ansr dependency).
- A typical config bundle lives under `configs/<name>/` and includes:
	- `train.yaml`: trainer, datasets, schedule, logging.
	- `dataset_*.yaml`: the data source (a `source:` block), padding, and prompt settings.
	- `catalog_*.yaml`: the generative catalog recipe (operator priors, expression-length distribution, literal/support priors, decontamination).
	- `tokenizer.yaml`: operators and special prompt tokens.
	- `model.yaml`: architecture, precision, and simplifier config.
- Keep paths relative; `load_config(...)` normalizes `./` and `{{ROOT}}`.

### How a dataset config consumes a catalog
`FlashANSRDataset.from_config` reads a `source:` block and hands it to a `symbolic_data.ProblemSource`. The source samples a catalog into ready-to-use problems under a usage policy (`sampling:`):

```yaml
# dataset_train.yaml
source:
  catalog: './catalog_train.yaml'   # name | local path | saved-catalog dir | inline {type: ...}
  sampling:
    n_support: prior                # generative recipes: draw the per-sample support size from the catalog's prior
    n_validation: 0                 # n_support: prior implies no validation split
    noise: 0.0
tokenizer: './tokenizer.yaml'
padding: 'zero'
```

`source.catalog` may be:

- an **inline** generative-catalog dict (`{type: lample_charton, ...}`),
- a **local path** to a catalog config YAML (e.g. `./catalog_train.yaml`),
- a **directory** holding a saved catalog, or
- a **curated name** resolved from the symbolic-data Hugging Face manifest (e.g. `fastsrb`, `feynman`, `nguyen`).

The training stream draws from a generative catalog. It refuses a finite one (a saved catalog, a curated name): each
of its workers would enumerate it from the first entry. A validation set that every pass reads whole is a fixed set
(below).

`sampling:` keys: `n_support` (`prior` for generative recipes, or an integer), `n_validation`, `noise`, and `problems_per_expression`.

### Fixed sets: a validation set in one file

A validation curve compares checkpoints, so every pass must read the same examples. A fixed set stores them in one
file, built once from a dataset recipe and then copied, never rebuilt:

```bash
python scripts/build_val_file.py --config ./configs/my_model/dataset_val.yaml \
    --output ./data/fixed_sets/my_model_val.npz --size 8192 --seed 0 --max-seq-len 512
```

The build draws the recipe's source with a generator seeded by `--seed` and keeps the first `--size` draws the stream
can serve. A draw it drops is named in the build log (`my_model_val.build.json`) with its skeleton and its reason: a
placeholder the source could not realize (`max_trials_exhausted`, `entry_error`) or a tagged form that is not finite
(`nonfinite_tagged_form`). The log also holds the file's `sha256` and `content_sha256`, the seed, the recipe's and the
catalog's sha256 with the files the catalog names, the package versions, and three check passes over the written
file (two at `--num-workers`, one at a single worker), which must each serve every entry once with byte-identical
content.

A dataset config serves the file with a `fixed_set` block (`path` relative to the config, or under `{{ROOT}}`):

```yaml
# dataset_val.yaml: the recipe the file was built from, plus
fixed_set:
  path: '{{ROOT}}/data/fixed_sets/my_model_val.npz'
  sha256: '<the build log's sha256>'
```

- The loader refuses a file with other bytes, and a config whose recipe differs from the one the file records,
  naming the keys that differ. `sha256` checks the file's bytes. The zip container stamps its members' times, so a
  rebuild from the same recipe and seed has the same `content_sha256` but another `sha256`: copy the file.
- Every pass serves the whole file. Worker `w` of rank `r` serves the entries `i` with
  `i % (world_size * num_workers) == r * num_workers + w`, in file order, in batches of at most the batch size; a
  share that does not divide evenly ends in a short batch.
- The file stores everything the source draws: the expression and its literals, the support and inputs, the domain
  rejection's outcome, the noise in y and x, outliers and error bars. The stream writes the target from it as it
  writes any problem. What a stream worker draws per example (the condition flag, the stated complexity, changes of
  units, distractors, missing values) comes from `default_rng([seed, i])`, so it is the same on every pass, worker
  and rank. Dropout and pre-encoder noise are off in evaluation.
- The trainer validates a fixed set whole: `val_size` must be null or the file's size. Each pass records every
  example's expression cross-entropy (`index`, `expression_ce_sum` in nats, `expression_tokens`, `conditioned`,
  `complexity_present`) in `<checkpoint_directory>/val_per_example/step_<k>.npz`, so two checkpoints compare paired
  by example. A pass that misses or repeats an entry is refused.

### Absent inputs and missing values

Every input number reaches the encoder as its IEEE-754 bits. The encoder reads a number it is *not* given as all of
its bits at 0 and a known number as all of its bits at +-1, so "not given" has one spelling: an unused column, an
absent error bar and a missing value alike. The dataset writes every such input as NaN. Missing values are an
optional prior of the training data:

```yaml
# dataset_train.yaml
missing_values:             # optional. Every key is required.
  p_instance: 0.25          # probability that an instance has missing values
  rate_min: 0.01            # its rate r is log-uniform on [rate_min, rate_max]
  rate_max: 0.4             # each shown column loses each value with probability ~ U(0, 2 r)
```

Missing values are drawn completely at random over the columns the encoder is shown (the law's own and any
distractors), a whole number at a time together with its error bars. y is never missing. The training noise on the
pre-encodings (`pre_encoder_noise_scale`) leaves absent inputs at exactly zero.

At inference, such a model takes NaN in `X` as a missing value. Each candidate is fitted on the rows where y and the
variables it reads are present (`flash_ansr.refine.candidate_view`), and is ranked by one two-part code over every row
with a finite y, in which a row it cannot predict is coded at the variance of y (`flash_ansr.scoring.ranking_fvu`;
see [Missing values](getting_started.md#missing-values)).

The `catalog_*.yaml` itself is a generative recipe; its `type: lample_charton` recipe carries the operator weights, the expression-length distribution, and the literal/support priors. This `catalog_train.yaml` *is* the training recipe (there is no shortcut "name" for it; it ships in the bundle).

## Minimal runnable example
```bash
./scripts/train.sh test   # uses tiny fixtures; finishes quickly
```
Produces checkpoints under `models/ansr-models/test/` with `model.yaml`, `tokenizer.yaml`, and `model.safetensors`.

## Helper scripts
- `./scripts/train.sh <config>`: convenience wrapper to launch `flash_ansr train` with the bundle (`configs/<config>/train.yaml`).
- `./scripts/audit_stream.py`: counts, first-batch digests and environment of a training config's stream (see [Auditing a config's stream before a run](#auditing-a-configs-stream-before-a-run)).

> Data generation moved out of flash-ansr: the model package consumes catalogs and no longer ships a data CLI or any data-generation helper scripts. The catalog/source/sampling API lives in [symbolic-data](https://github.com/psaegert/symbolic-data); use its tooling to build, save, and publish catalogs. The helper script and `configs/` bundles referenced here live in the repository, not the PyPI wheel; clone the repo to use them.

## Full training workflow
1. **Decontaminate against benchmarks** (training-time exclusion): the generative catalog excludes every skeleton listed in its registered holdout catalogs, so the data-generating process never samples a held-out benchmark skeleton. Add a `holdout_pools:` list to the `catalog_*.yaml` recipe (this is the mechanism `FlashANSRDataset` actually honors, since it builds the catalog from this config):
    ```yaml
    # catalog_train.yaml
    type: lample_charton
    # ... operator weights, priors ...
    holdout_pools:
      - "fastsrb"                            # a curated catalog NAME (resolved from the HF asset repo)
      - "./data/my_model/fastsrb_holdout"    # ...or a path to a saved catalog directory to exclude
    ```
    Each entry is a curated catalog **name** (`fastsrb`, `feynman`, ..., or a `name@version` resolved from the HF asset repo — the shipped bundles use names), a **path** to a saved catalog directory, or a `LampleChartonCatalog` instance when building in Python; the catalog caches those skeletons and drops any generated expression that matches one. Matching is structural and constant-agnostic, so a generated `x1..` skeleton is excluded if it matches a held-out benchmark expression's structure. Use `holdout_pools: []` (or omit it) for non-benchmark use; if you skip it, benchmark eval numbers (e.g. FastSRB / Feynman) may be contaminated. Build the holdout catalog with the `symbolic_data` API (see step 3) and save it to the directory you reference here.
2. **Configure the catalog and dataset**: adjust `catalog_*.yaml` (operator priors, expression-length distribution, literal/support priors) and `dataset_*.yaml` (the `source:` block) inside your chosen bundle.
3. **Prepare the validation set**: write `dataset_val.yaml` as the recipe to validate on, build it into one file
   with `scripts/build_val_file.py`, and add the `fixed_set` block the build prints (see
   [Fixed sets](#fixed-sets-a-validation-set-in-one-file)). Run from the project root so relative paths resolve.
4. **Launch training**:
    ```bash
    # -ci/--checkpoint-interval: checkpoint every 250k steps
    # -vi/--validate-interval: validate every 10k steps
    flash_ansr train \
    -c "./configs/my_model/train.yaml" \
    -o "./models/ansr-models/my_model" \
    -v \
    -ci 250000 \
    -vi 10000
    ```
5. **Logging**: enable/disable W&B logging via `--mode` (`online` / `offline` / `disabled`).
6. **Resume**: continue from any checkpoint directory using `--resume-from` (optionally `--resume-step` when the step cannot be inferred).

### Optimizer and auxiliary losses

`train.yaml` names the optimizer and its keyword arguments:

```yaml
optimizer:
  name: AdaMuon            # or any torch.optim / torch_optimizer class, e.g. AdamW
  kwargs:
    lr: 1                  # multiplied by lr_schedule
    weight_decay: 0.1      # AdaMuon: the hidden weight matrices
    adam_weight_decay: 0.01  # AdamW side: lookup tables, learned constants, the heads' final projections
    betas: [0.9, 0.95]     # the AdamW side
    momentum: 0.95         # AdaMuon's coefficient for both of its moments
    nesterov: true
    ns_steps: 5
```

`AdaMuon` (Si, Zhang, Shen 2025, arXiv:2507.11005) applies the sign-stabilized, orthogonalized,
variance-normalized and RMS-aligned update to the hidden weight matrices and AdamW to
everything else, inside one optimizer, so checkpoints, resume and the schedule work as for AdamW.
Because the update is RMS-aligned to Adam's, an AdamW learning-rate schedule is reused unchanged.

Which parameter gets which update follows one rule (`flash_ansr.train.optimizers.ROLE_RULE`):
**a parameter's optimizer follows how its input enters.** Every dense linear map (an `nn.Linear`
weight) is a hidden matrix and uses AdaMuon, except the output heads' final projections; lookup
tables (`nn.Embedding`, one-hot input), those output projections and the input-independent
parameters (biases, norm gains, learned constant tensors such as inducing points and seed vectors)
use AdamW. `parameter_roles` derives every role from the module type; the model only names its
output heads (`FlashANSRModel.output_projections`). A layer added later gets its role from what it
is.

The rule covers the layers that read the raw numeric input too: the encoder's projection of the
support rows and the decoder's projection of numeric tokens. Both are dense maps over an
always-active bit vector, not lookup tables. On AdamW, a run of coherent sign-like steps there
shifts every instance's encoding alike and can erase what the encoding says about the data.
Models trained before the rule kept them on AdamW; flash-ansr 0.20.2 is the last release that
builds that grouping, and the optimizer block's `input_projections` refuses any value but `adamuon`.

`module_grad_norms: true` logs the gradient norm of every module before clipping, every step, as
`grad_norm/<module>` (the module path cut to `module_grad_norm_depth` components, default 3, so
`encoder.embedding`, `encoder.isabs.0` and `decoder.layers.3` each get one).

Two auxiliary terms join the cross-entropy: `outlier_loss_weight` (the per-point outlier head)
and `z_loss_weight` (PaLM's log² Z in fp32, the restoring force on the loss-flat shared logit
offset; 0.0 turns it off). The logit scale is logged every step as `train_log_z`,
`train_logit_absmean` and `head_row_norm_max` (with validation twins): a drift there shows up
long before it costs loss.

### Long batches in pieces, sequences over the length

`gradient_accumulation_steps: K` takes every batch in K micro-batches. `length_split` takes only the long ones in
pieces, for memory:

```yaml
length_split:
  above_tokens: 512      # a batch whose targets pad past 512 tokens ...
  micro_batches: 2       # ... is taken in 2 micro-batches; any other batch in one piece
```

- The padded length is the one `collate` pads the batch to: the next power of two of its longest target.
- A step in pieces trains the same objective as the step in one piece: each loss is the token-weighted mean over the
  whole batch (every piece normalized by the whole batch's counts), never a mean of the pieces' means, so pieces of
  unequal target lengths weigh every token alike.
- `n_split_steps` (logged every step, kept in `training_state.pt`) counts the steps taken in pieces.
- `length_split` needs `gradient_accumulation_steps: 1` and a single process; a data-parallel run refuses it.

A training sequence longer than `decoder_max_seq_len` is never truncated. The dataset option `overlong` decides what
happens to it:

- `raise` (the default) stops the stream with an error that names the sequence.
- `redraw` drops the whole problem, formula and data, and the next draw takes its row. The stream counts these in
  `n_overlong_redrawn`, logged with the other stream counters (`data/n_overlong_redrawn`). Training data are then
  conditioned on fitting the length; the counter says how often that bit.
- `redraw_formula` decides earlier: the catalog draws another formula, by its own redraw rule and before any data are
  drawn, for one whose training sequence cannot fit. It needs a generative catalog of a symbolic-data with
  `length_test`.
  - The formula is measured as the stream writes it: the tagged canonical form in the catalog's canon, numbers in the
    vocabulary's constants format, `<bos>`, `<eos>` and the expression wrappers. A stated complexity does not count,
    since the stream leaves the block out where it would not fit.
  - With a `units_block`, a number a change of units can re-value counts as one token, the shortest it can become. So
    no formula is redrawn that some units would make fit, and one the drawn units write too long is redrawn whole, as
    under `redraw` (`n_overlong_redrawn`).
  - `n_overlong_formulas_redrawn` counts the formulas redrawn for their encoded length, and
    `n_overlong_stored_redrawn` those over the catalog's `sample_strategy.max_length`, which are never encoded. Set
    `max_length` well above the decoder's length, so that the second stays small.
  - SimpliPy reads formulas of up to 4,096 tokens. One that is longer, as stored or in the tagged dialect, cannot be
    written as a target. If `max_length` lets it through, it is redrawn and counted in `n_overlong_formulas_redrawn`.
  - The stream takes the canonical form the test computed and does not compute it again, so a kept formula costs
    almost nothing more.

A fixed set serves every entry and still raises on one over the length. `overlong` is part of the recipe a fixed set
records. A build with `redraw_formula` redraws the formulas that cannot fit, as training does. It also draws each
entry's units as the stream will, and drops a draw those units write too long: the build log names it
(`longer_than_max_seq_len`), and the next draw is tried for the same entry. A build with `redraw` tests no length and
fails on an over-length entry.

### Auditing a config's stream before a run

`scripts/audit_stream.py` draws problems from a training config's stream as training would (the config's batch size,
the model's `decoder_max_seq_len`) and writes a JSON record:

```bash
PYTHONHASHSEED=0 python scripts/audit_stream.py --config ./configs/my_model/train.yaml \
    --output my_model.audit.json --n-problems 20000 --num-workers 8
```

- **Counts:** the stream counters over the problems drawn (`n_overlong_redrawn`, the value and placeholder counters,
  the units counters, and so on), the batches a `length_split` block would take in pieces, and quantiles of the
  target lengths. The counts draw fresh entropy, so two runs agree in distribution, not byte for byte.
- **Hashes:** sha256 digests of the first batches of the seeded one-worker stream, over every collated tensor. They
  repeat on the same machine with the same packages and the same `PYTHONHASHSEED`. Some sources' draws depend on the
  process hash seed, so set it whenever digests are compared.
- **Environment:** the Python and platform, `PYTHONHASHSEED` as set (`null` if unset: a random seed per process), and
  for each package its version, the source pip installed it from where recorded (VCS commit, archive URL and hash,
  local directory) and the file its module was imported from. A version string does not identify a pre-release
  build, and code imported through `PYTHONPATH` differs from the installed metadata: compare the module file.

A stream error ends the audit with that error, as it would end training. The same record is available in Python
from `flash_ansr.data.stream_audit.audit_stream`.

### Resuming training
- Checkpoints are written under `<output-dir>/checkpoint_<step>/` when `-ci/--checkpoint-interval` is set. Each checkpoint contains `model.safetensors` (model, with `model.yaml` and `tokenizer.yaml`), `optimizer.pt`, `lr_scheduler.pt`, `scaler.pt`, and `training_state.pt` with the recorded `step` (and `n_split_steps`).
- Resume with the same config you trained with and point `--resume-from` at the checkpoint directory:
    ```bash
    flash_ansr train \
    -c "./configs/my_model/train.yaml" \
    -o "./models/ansr-models/my_model" \
    --resume-from "./models/ansr-models/my_model/checkpoint_250000" \
    -v
    ```
- The trainer infers the global step from `training_state.pt` or the folder name (`checkpoint_<step>`). If you renamed the folder or the metadata is missing, supply `--resume-step <step>` to realign the optimizer and LR schedule.
- The run keeps training until the target `steps` from the config are reached, so keep that value consistent when resuming.

### Several GPUs on one node
`flash_ansr train` runs data-parallel when `torchrun` starts it, one process per GPU (NCCL; gloo on the CPU):
```bash
torchrun --standalone --nproc_per_node=4 -m flash_ansr train \
-c "./configs/my_model/train.yaml" \
-o "./models/ansr-models/my_model" \
-v \
-ci 250000 \
-vi 10000
```
`NPROC_PER_NODE=4 ./scripts/train.sh <config>` does the same.

- `batch_size` stays the global batch. Each of the N ranks draws `batch_size / N` examples per step from its own data
  stream; `-w/--num_workers` is the worker count of each rank's stream. No stream is seeded: every batch is drawn from a
  seed of its own, fresh random bits from the operating system, so the workers of a rank, and the ranks, draw
  independent problems.
- Every rank holds the whole model and optimizer state. DistributedDataParallel averages the gradients (in fp32), and
  each loss is normalized by its count over all ranks (supervised tokens; valid points for the outlier loss), so N
  ranks take the step one process takes at the whole batch, up to the order of summation. AdaMuon splits each
  shape's Newton-Schulz stack over the ranks and gathers the results.
- Rank r re-seeds torch with its initial seed + r once DDP has broadcast the weights, so each rank draws its own
  dropout masks and pre-encoder noise.
- The logged values describe the global batch. Rank 0 logs to W&B, prints and writes the checkpoints, which have the
  single-process format: a checkpoint resumes at any number of ranks with the same `batch_size`, and a resume at
  another global batch is refused (`training_state.pt` records it). A checkpoint holds no stream state, so a resumed
  run draws new streams, as a single-process resume does.
- At its own world size a checkpoint resumes bit for bit. At another, the run continues from the same state, and each
  step then sums in the new world size's order. Under AdaMuon that can part the trajectories at the scale of the
  learning rate: it orthogonalizes sign(momentum), and an entry at rounding level can change sign.
- A fixed validation set is split over the ranks entry by entry (rank `r` of `N`, worker `w` of `W` serves the
  entries `i` with `i % (N * W) == r * W + w`), so the ranks together read the whole file once per pass. They add
  their sums and counts, and gather the per-example record. A streamed validation set splits `val_size` evenly over
  the ranks, each drawing its share from its own stream.
- Refused by name: a `batch_size` that does not split evenly over the ranks, `gradient_accumulation_steps` other than
  1, a pre-compiled dataset, which would give every rank the same batches, and a finite catalog outside a fixed
  set (a frozen or declarative set), which every stream worker would enumerate from its first entry.
- With `compile_mode`, the wrapped training forward is compiled. CUDA graphs (`reduce-overhead`) and DDP's gradient
  communication can conflict; if they do, use `max-autotune-no-cudagraphs`.

## Data loader/runtime tips
- `FlashANSRDataset` wraps a `ProblemSource` and uses multiprocessing; call `dataset.shutdown()` if you exit to minimize chances of hanging processes.
- Training uses [automatic mixed precision (AMP)](https://docs.pytorch.org/docs/stable/amp.html) and [torch.compile](https://huggingface.co/docs/transformers/en/perf_torch_compile)

### When a data worker dies

A worker process of the stream can die by a signal: the system kills it when memory runs out, or native code crashes.
The stream replaces it and goes on.

- **The log.** Each death is one warning line with the worker's number, its process id, the signal, the batches it had
  delivered, what it was doing, the draw it was on, and the number of deaths so far. A SIGKILL that the stream did not
  send reads "killed from outside, possibly out of memory"; the kernel log then says more.
- **The draw.** In an unseeded stream, as every training run has, the line names the seed of the lost batch and the row
  the worker was drawing.
  `dataset.iterate(steps=1, batch_size=<as before>, num_workers=1, seed=<seed>)`, with the other settings as before,
  makes that batch again, so you can see whether the crash repeats. For a training run these are the rank's batch size
  and `max_seq_len=<the model's decoder_max_seq_len>`. Nothing else is needed: an unseeded stream gives every
  batch a seed of its own, 128 random bits from the operating system, and the batch depends on no other batch, worker or
  rank. The seed comes from no generator of the run, so a run that resumes never draws the batches of the first start
  again, and two ranks never draw the same one.
  A catalog that samples from a loaded set of skeletons also needs the same `PYTHONHASHSEED`, which orders the set. Set
  it before you start the run: unset, it is random in every process, and such a batch can't be made again.
  In a fixed set the line names the file entry instead.
- **The batch.** A new worker starts with the same configuration and fills the slot with a new batch, from a new seed.
  The lost batch is not drawn again by itself, so one expression that crashes its worker each time can't stop the run.
  A stream still yields as many batches as it was asked for, and a pass of a fixed set still serves every entry once.
- **The limit.** The dataset option `max_worker_deaths` (default 10) is the number of workers a stream may lose within
  1000 batches. One more stops it with an error that lists each death as the log does. `0` stops at the first death.
  The option is no part of the recipe a fixed set records.
- **The counter.** `data/n_worker_deaths` is logged with the other stream counters at every step, zero included. In a
  data-parallel run it is the sum over the ranks. Each rank has a stream of its own and replaces its own workers, and
  the other ranks wait for its next batch. `data/n_val_worker_deaths` is the same count for the validation stream, up
  to the last validation pass before the step; deaths in a run's final pass are in the log only.
- **Seeded streams.** With `iterate(seed=...)`, a worker draws all its batches from one generator. The new worker
  draws and drops the batches the dead one had delivered and then draws the lost one again, so the stream stays the one
  its seed names. The log line names the row, the batch's number and the stream's seed. `iterate` with that seed and
  `steps=<batch>` makes the lost batch again as its last one; it draws all batches before it too. For worker 1 and up,
  iterate with the stream's own number of workers; `dataset.last_batch_worker` says which worker filled a batch.
  A source that ends (a `size` in its `sampling` block) is streamed like this without a seed too: the stream picks one.
- **How it starts.** Every worker, a replacement too, is a fresh process (`spawn`), never a fork of the main process,
  which may be using CUDA.
- An exception in a worker is not a death: it stops the stream with its message and traceback. So does a panic in Rust
  code. A worker that exits by itself without a message, for example because an import fails while it starts, stops the
  stream too; the reason is then in its error output.
- A worker that is alive but stuck is not noticed: the stream waits for it.

## Adding a new config
- Copy a full run bundle (e.g. `configs/v25.0-T8.3-M/`); its `tokenizer.yaml` is the `uint_frac_masked` vocabulary.
  For targets that write exact numbers as values, declare `constants_format: "uint_frac_exact"` and add the
  digit tokens `_0`..`_9` and `<e>` to `special_tokens` (the format needs `neg` among the operators). The stream
  then counts, per batch, the free parameters written as values (`n_fittable_values`) and as `<constant>`
  (`n_fittable_placeholders`, of which `n_fittable_pi` SimpliPy writes with pi factored out).
- Update paths and tokenizer/operator choices; ensure special prompt tokens exist before enabling prompt features.
- Prefer cloning configs instead of mutating in-place to keep saved YAMLs portable.

## Validation during training
- Validate on a fixed set (see [Fixed sets](#fixed-sets-a-validation-set-in-one-file)): every pass reads the same
  examples, and each example's cross-entropy is recorded per pass.
- Set the validation frequency (`-vi/--validate-interval`) to track generalization.
- Every per-task training metric has a validation twin (`ce_split/train/...` and `ce_split/val/...`). A validation
  recipe with the training stream's per-example draws (the condition flag, the stated complexity, changes of units,
  distractors) at the training rates gives each curve its twin over the same mix.

## Exporting checkpoints
- Use `FlashANSRModel.save` outputs (`model.yaml`, `tokenizer.yaml`, `model.safetensors`) together; consumers expect the trio.
