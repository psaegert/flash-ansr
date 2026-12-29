# Changelog

All notable changes to Flash-ANSR are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **The exact constants format** (`constants_format: "uint_frac_exact"`, `flash_ansr.utils.numerals`). A target writes
  every structural number as its value, at any size, and every free parameter that SimpliPy keeps exact at a digit
  budget of 3 (`SimpliPyEngine.number_form(value, digits=3)` is `'exact'`: `1/2`, `20`, `22.3`, `1e23`) as its value
  too; any other free parameter is `<constant>`. Integers above 100 continue with the digit tokens `_0`..`_9`,
  integers from `10^6` on end in `<e> k`, and a negative value is `neg` before its magnitude. Under a change of units
  the written value is the literal's exact value in the new units. The format is read from the vocabulary; checkpoints
  in `uint_frac_masked` load and decode as before, and both formats read through one reader. The stream counts the
  free parameters written as values and as `<constant>` (`n_fittable_values`, `n_fittable_placeholders`,
  `n_fittable_pi`). `flash_ansr.data.streaming.target_numerals` is the per-site decision; `prior.encode_candidate`
  writes candidates in the tokenizer's format.
- **Long batches in pieces** (`length_split: {above_tokens, micro_batches}` in `train.yaml`). A batch whose targets
  pad past `above_tokens` is taken in `micro_batches` micro-batches with the whole batch's token-weighted loss; any
  other batch in one piece. `n_split_steps` counts the steps taken in pieces. Single process, with
  `gradient_accumulation_steps: 1`.
- **Sequences over the decoder's length can be redrawn** (`overlong: redraw` in a dataset config): the whole problem is
  dropped and counted in `n_overlong_redrawn`. The default, `raise`, stops the stream as before.
- **A limit for lost data workers** (`max_worker_deaths` in a dataset config, default 10): the number of worker
  processes a stream may lose within 1000 batches before it stops with an error that lists every death. The stream
  counter `n_worker_deaths` counts them, zero included. A training run logs the validation stream's count beside it, as
  `data/n_val_worker_deaths`.
- `FlashANSRDataset.token_bucket_length(batch)`: the target length `collate` pads a raw batch to.
- **Formulas can be redrawn by their encoded length** (`overlong: redraw_formula` in a dataset config): the catalog
  draws another formula, by its own redraw rule and before any data are drawn, for one whose training sequence cannot
  fit the decoder (`flash_ansr.data.streaming.LengthTest`). The stream counters
  `n_overlong_formulas_redrawn` and `n_overlong_stored_redrawn` count the formulas refused by that test and those over
  the catalog's own `sample_strategy.max_length`. A fixed-set build in this mode also drops, by name in its log
  (`longer_than_max_seq_len`), a draw whose sequence is too long in the units its entry gets. Needs a symbolic-data
  with `length_test`. The other modes are unchanged.
- **A stream audit** (`scripts/audit_stream.py`, `flash_ansr.data.stream_audit`): the stream counters, the batches
  `length_split` would take in pieces and the target lengths over N problems of a training config, sha256 digests of
  the seeded stream's first batches, and the environment (`PYTHONHASHSEED`, package versions, install sources and
  imported module files), as one JSON record.
  - It also counts the problems whose target holds `np.pi` or `np.e` (`n_problems_with_ground_constant`), and writes
    fixed expressions holding them through the stream's own steps and through `prior.encode_candidate`
    (`ground_constant_cases`: per case, whether the stream wrote it and whether the candidate has the same token ids).
- **Written values are fitted after the placeholders** (`RefineConfig.value_spans: "freeze_then_free"`, with
  `scope: "fittable"`). Round one fits the placeholders only and keeps every value the model wrote at a fittable site
  as written; a candidate without placeholders is evaluated as written. A duplicate of the expression the model wrote
  then frees the written values from one start (round one's optimum for the placeholders, the written value for each
  value), with no restart search after it. Both stand in the pool and the ranking decides, so a freed value replaces
  the written one only where the data pay for its digits. The typed thaw (`typed_spans`) starts from whichever of the
  two scores better. If round one has no valid fit, the candidate is fitted as without the cascade. In round one's
  canonical form a literal that holds a fitted value (alone, or merged with a written one) is a slot. Rows carry
  `value_frozen` and `value_thaw` (also in the candidate ledger, where the duplicate is a row of its own) and the scope
  their fits belong to; result entries keep that scope and `deserialize_results_payload` rebuilds each refiner under it.
  The default, `"refine"`, fits a written value like a placeholder, as before.

### Changed
- **The candidates of a fit keep one order at any number of workers.** The refinement returns them in the order they
  were drawn: on the pool forked for one call, on the persistent pool and in a serial fit. Candidates that tie in the
  ranking (equal score, equal expression) have the same places in every run. After a candidate raises an error, the
  candidates that have not begun are not fitted.
- **The longest candidates of a fit are handed to the workers first, each on its own.** The order follows a rank known
  before the fit: tokens times the square of the number of constants plus one (`flash_ansr.refine.fit_effort`). So no
  worker begins a long fit when the others are nearly through. Short candidates travel in small groups, and with more
  than 1 MB of data per candidate on the persistent pool in larger ones, about eight per worker at most, because each
  group carries the data. Results and their order do not depend on it.
- **A seed per batch in unseeded streams.** `FlashANSRDataset.iterate` without `seed` gives every batch 128 random bits
  from the operating system as its seed, and the batch is a function of that seed alone: the first batch of
  `iterate(num_workers=1, seed=<seed>)` with the same settings. With `n_per_equation` above 1, the last expression of a
  batch gets fewer problems when the batch is full. Streams with a `seed` and fixed sets give the batches they gave
  before.
- **Saved fit results are format 7**: each candidate adds `value_frozen` and `value_thaw`. A format-6 result still
  loads, with both at their defaults.
- **SimpliPy is pinned to a commit** that carries `SimpliPyEngine.number_form`, which no SimpliPy release has yet.
  Installing flash-ansr builds SimpliPy from source (a Rust toolchain is needed). The pin is replaced with the release
  that carries `number_form` before the next flash-ansr release.
- **The T8.3 validation recipe reads the training mix.** `dataset_val.yaml` takes the training stream's per-example
  draws at the training rates: condition dropout 0.1, changes of units (`units_block`) and distractors
  (`distractor_block`). Every per-task training curve then has a validation twin over the same mix, the conditioned
  and unconditioned branches split as in training (`ce_split/val/expression/data_cond`, `/data_uncond`).
- **Options of the T8.3 recipe that have one value now.** A config that writes the value is accepted and the key
  ignored; any other value is refused with a message that names the key (flash-ansr 0.20.2 is the last release that
  builds the others); an absent key means the value. The T8.3 configs no longer write these keys.
  - The input encoding (model config): `pre_encoder_bits: 64`, `sanitize_input_num: true` and
    `encoder_absent_inputs: zero`.
  - The encoder: `encoder_attn_norm`, `encoder_ffn_norm` and `encoder_output_norm` are `rms_set`,
    `encoder_block_norm_position: pre` and `encoder_mask_query_norms: true`. Every encoder attention block is
    pre-norm with mask-aware RMS set norms, and its query-stream norms read a padded set's valid rows only.
  - The head and the unconditioned memory: `head_pre_logits_norm: false`, `head_fp32: true`,
    `optional_condition: true` and `null_memory_init_seed: 0`. Every model carries the learned `null_memory`, so
    `guidance_weight` is no longer refused at load.
  - The decoder: `decoder_block_self_attn_norm`, `decoder_block_cross_attn_norm`, `decoder_block_ffn_norm`,
    `decoder_cross_attn_kv_norm` and `decoder_output_norm` are `rms`, `decoder_block_norm_position: pre`,
    `decoder_use_rope_self_attn: true`, `decoder_use_rope_cross_attn: false`, `decoder_data_mode: cross_attention`
    and `decoder_data_norm: rms`. Every block is pre-norm with RMSNorm, has RoPE on self-attention only, and
    cross-attends to the RMS-normalized encoder memory.
  - The data (dataset config and `FlashANSRDataset`): `absent_inputs: zero` and `padding: zero`. Random padding
    needed `nan_bits` absent inputs, so it went with them.
  - Training (train config): `cross_entropy: margin`. The trainer's loss is `margin_cross_entropy`, the same value
    as the fused log-softmax form with exact target gradients at any margin; the fused training path is removed.
  - Changed defaults, for a config that leaves a key out: `pre_encoder_bits` 32 -> 64, `sanitize_input_num`
    false -> true, `encoder_absent_inputs` and the dataset's `absent_inputs` `nan_bits` -> `zero`, the three
    encoder norms `none` -> `rms_set`, `encoder_mask_query_norms` false -> true, `optional_condition`
    false -> true, `decoder_use_rope_self_attn` false -> true, the optimizer block's `input_projections`
    `adamw` -> `adamuon`, and `cross_entropy` `softmax` -> `margin`. Every T8.3 config already wrote these values, so the T8.3 models and golden fixtures are
    unchanged.
- **The validation losses are means over the validation set's supervised tokens.** `val_ce_loss`, `val_z_loss`
  and `val_loss` averaged the per-batch means, each weighted by its batch's padded length, so they moved with the
  batch size and the padding. Each is now a sum over every supervised token of the validation set divided by the
  number of those tokens, and `val_ce_loss` is computed with `margin_cross_entropy`, the training loss's form (the
  same value as the fused log-softmax up to rounding). A validation curve logged by an earlier version uses the old
  definition: a comparison against one must recompute it or say so.
- **A self-attention block (SAB) builds no key/value norm.** Its fused `w_qkv` reads only the query stream, so its
  `norm_kv` was computed each forward and discarded, and it never received a gradient. ISAB and PMA keep theirs, since
  their cross-attention reads the key/value stream. Outputs are unchanged (the T8.3 golden fixtures hold bit for bit).
  A state dict carrying `encoder.sabs.*.mab.norm_kv.*` no longer loads; models trained before this change run on their
  pinned releases.
- **Attention over a set or over the encoder memory has no key bias.** A key bias b adds the same q . b to every
  logit of a query, which softmax cancels, so its gradient is zero in exact arithmetic and an optimizer step moved it
  by rounding noise alone. The encoder's attentions (SAB, ISAB, PMA) build their fused projection without a bias and
  add the query and value biases after the split (`q_bias`, `v_bias`); the decoder's cross-attention key projection
  has no bias. Decoder self-attention keeps its key bias: rotary embeddings rotate it by position. With the same
  weights, outputs agree with the previous code up to rounding; the T8.3 golden fixtures were regenerated. The
  v25.0-T8.3-M shape trains 16,640 parameters fewer. A state dict carrying the removed biases (`w_qkv.bias`,
  `w_kv.bias`, `cross_attention.w_k.bias`) no longer loads; models trained before this change run on their pinned
  releases.
- **Saved `FitResult`s move to format 6**, which adds each candidate's `n_rows`, `coverage` and `fvu_all` and its
  error-bar fit (`wfvu`, `wfvu_all`, `chi2`, `ndf`, `chi2_ndf`); the ranking reads them. A result saved in an earlier
  format is refused at `FitResult.load` with a message saying so; re-run the fit.
- **AdaMuon's parameter groups follow one rule, derived from the module types.** A parameter's optimizer follows
  how its input enters: every dense linear map (an `nn.Linear` weight) uses AdaMuon, except the output heads' final
  projections; lookup tables (`nn.Embedding`), those projections and the input-independent parameters (biases, norm
  gains, learned constant tensors) use AdamW (`flash_ansr.train.optimizers.ROLE_RULE`). `parameter_roles` derives
  every role from it; models name only their output heads (`output_projections()`). `FlashANSRModel.parameter_roles`,
  the hand-written list it replaces, is removed. Learned constant tensors (inducing points, seed vectors, the null
  memory) get their own role, `constant`, in the same AdamW group as before.
- **The dense input projections are on AdaMuon.** The encoder's projection of the support rows and the decoder's
  projection of numeric tokens were on AdamW as "input embeddings". They are dense maps over an always-active bit
  vector, so they get orthogonalized updates: AdamW's sign-like steps there shift every instance's encoding alike.
  The optimizer block's `input_projections` has one value, `adamuon`: written with it, the key is ignored; `adamw`
  or any other value is refused by name. A checkpoint trained before the rule does not resume: its optimizer state
  does not fit the groups, and the error says why. flash-ansr 0.20.2 is the last release that builds that grouping.
- **Requires simplipy 0.16, which writes every number as one token.** The spelling first shipped in simplipy 0.15.2,
  which was yanked on 2026-12-08 and returns as the 0.16 minor release.
  - Examples: `* 4/9 x1`, `pow x1 3/2`, `+ x1 1/1.01`. Before, a numeric ratio in a product stayed split
    (`/ * 4 x1 9`), so it held two literals for one degree of freedom.
  - The fraction numeral `p/q` has a numerator that is an integer and a denominator that is an integer or a
    terminating decimal. It is one exact number: `1/1.01` is 100/101.
- **Requires symbolic-data 0.21.1**, built on simplipy 0.16, the release with the structure x shape noise model,
  errors in x and error bars that the T8.3 stream draws. 0.21.1 adds what the stream's counters and fixed sets use:
  a placeholder names the skeleton it could not realize, and `ProblemCatalog.from_npz(path, indices=...)` reads
  only the listed problems. symbolic-data 0.19 requires simplipy below 0.16, so the two
  pins could not be installed together.
- **The default engine is `acj-4-llm_0.16`, and the mode formerly named `f64` is written `Mode.strict`.** simplipy
  0.16 refuses the 0.15 engine and the old mode names `f64` and `default`.
  - The description length is now `complexity(e, certified=True, mode=Mode.strict)`.
  - The training configs list `simplipy_engine_modes: ['strict', 'permissive']`.
  - The rename alone changes no output: `f64` was the old name of the same mode.
- **In the tagged dialect, the dataset requires only the operator tokens a tagged target can hold.** That is every
  engine operator except `+ - * / inv` and the declared `max` / `min`, plus the delimiters and the lattice bags
  (`flash_ansr.data.serialization.tagged_target_tokens`). The explicit dialect still requires every engine operator.

### Added
- **Idle workers help with the constant fits that are still running** (`compute={"share_starts": True}`, the default).
  A candidate is fitted from `n_restarts` starting points. When a problem's candidates run out, a worker without one
  takes single starting points of the fits that other workers are at.
  - Constants, scores, prices and order are the same bit for bit with and without it. All starting points of a fit are
    drawn before the first is fitted, in the same order from the same random stream, and the outcomes go back under
    the number of their start.
  - A start is calculated by the owner of the fit when the worker that took it dies or is interrupted by a signal.
  - It works on both worker pools. Where a system has no file locks (Windows), or gives none, every worker fits its own
    starts, as with `share_starts: False`.
  - The main process keeps three files open for each worker, and two with `share_starts: False`.
- **`fit(y_err=)` weights the constant fit and the ranking.** With error bars of y (and the new
  `RefineConfig.error_weights='auto'`, the default) each residual is divided by the bar on its side: the upper bar
  where the candidate lies above the point, the lower bar where it lies below, the other side where that one is zero
  or missing (an empty bin of a histogram of counts). The constants minimize chi2 on every refinement path (restarts,
  the refit of a merged canonical form, the constant ladder, pruning variants, the missing-values rows, serial and
  pooled workers). The ranking's fit term becomes the weighted FVU, chi2 over the weighted variance of y, with the
  description length on top unchanged. Each candidate reports `chi2`, `ndf`, `chi2_ndf` and `wfvu`; `fvu` stays the
  unweighted FVU. One bar for every point (a scalar) gives exactly the constants and order of a fit without bars. A
  row with a finite y and no usable bar on either side raises a ValueError. `error_weights='off'`
  fits and ranks as before, and the bars reach the encoder only; without `y_err` nothing changes. `x_err` is not
  used in the fit.
- **Data-parallel training on the GPUs of one node.** `torchrun --standalone --nproc_per_node=N -m flash_ansr train`
  runs one process per GPU (`NPROC_PER_NODE=N scripts/train.sh` does the same). `batch_size` is the global batch:
  each rank draws its share from its own stream. Every loss is normalized by its count over all ranks, so N ranks
  take the single-process step up to the order of summation, and AdaMuon splits each shape's Newton-Schulz stack
  over the ranks. Each rank draws its own dropout masks and pre-encoder noise, and its stream workers draw from
  fresh OS entropy, as in one process. Rank 0 logs and writes checkpoints in the single-process format, which resume at any number of
  ranks with the same global batch (bit for bit at the same number; a resumed run draws new streams); validation
  is split over the ranks. A data-parallel run refuses gradient accumulation, a global batch that does not split
  evenly, pre-compiled datasets and finite catalogs. A run that `torchrun` did not
  start is unchanged. See "Several GPUs on one node" in `docs/training.md`.
- **Checkpoints record the global batch** (`global_batch` in `training_state.pt`), and a resume at another
  `batch_size` is refused. A checkpoint written before has no record and resumes as before.
- **The stream counts the problems the source could not realize.** symbolic-data yields a placeholder for an entry
  it could not realize, and the worker skips it. `n_placeholders_skipped` counts these skips, logged with the other
  stream counters (`data/` on wandb); `placeholders_skipped_reason/max_trials_exhausted` and `/entry_error` split
  the count by reason. A placeholder that names its skeleton (symbolic-data names it for generated entries)
  also counts once under `placeholders_skipped_op/<operator>` for each catalog operator in that skeleton, so the
  per-operator counts overlap; one that names none counts under `placeholders_skipped_unnamed`.
- **Fixed sets: a validation set stored in one file, served whole on every pass.** `scripts/build_val_file.py`
  draws a dataset recipe once (seeded), drops by name the draws the stream cannot serve (a placeholder, by reason, or
  a tagged form that is not finite; the domain rule is unchanged), writes the realized problems as a frozen
  symbolic-data `.npz`, and writes a build log beside it: the seed, every dropped draw with its skeleton and reason,
  counts by reason, the catalog and the files it names (e.g. a holdout list) by sha256, the package versions, and the
  checks. A dataset config serves the file with `fixed_set: {path, sha256}`; the loader refuses a file with other
  bytes and a config whose recipe differs from the one the file was built from, naming what differs.
  - Each pass serves every entry exactly once over all ranks and workers: worker `w` of rank `r` serves the entries
    `i` with `i % (world_size * num_workers) == r * num_workers + w`, in batches of at most `batch_size` (a share
    that does not divide ends in a short batch), and each batch carries `index`, the file indices of its rows.
  - The stream worker's own draws for an entry (the condition flag, the stated complexity, a change of units,
    distractors, missing values) use a generator seeded from the file's seed and the entry's index, so an entry's
    tokens and data are the same on every pass, in every worker and on every rank. The build serves the file three
    times (two worker counts) and fails unless every entry's content is byte-identical.
  - The trainer validates a fixed set whole: `val_size` must be null or the file's size, a data-parallel run splits
    it over the ranks (a fixed set lifts the refusal of finite catalogs), and a fixed set is refused as training
    data. Each pass records every example's expression cross-entropy (`index`, `expression_ce_sum`,
    `expression_tokens`, `conditioned`, `complexity_present`), refused unless every entry was evaluated once;
    rank 0 writes it to `<checkpoint_directory>/val_per_example/step_<k>.npz`, so two checkpoints compare paired by
    example.
  - A finite catalog outside a fixed set is refused by `iterate` (each stream worker would enumerate it from its
    first entry).
- **`FlashANSRDataset.last_batch_worker`** names the stream worker that filled the batch `iterate` yielded last
  (diagnostics); each worker reports its index with the batches it fills.
- **`FlashANSRDataset.iterate(seed=...)` makes the stream reproducible.** Worker `i` draws from the generator seeded
  `(seed, i)`, so the same settings and worker count write the same instances. With one worker the batch order is
  reproducible too; with several, the order still depends on timing. `None` (the default) draws fresh entropy, as before.
- **Golden fixtures for the T8.3 recipe** (`tests/test_golden_t83.py`, written by `tests/data/make_golden_t83.py`).
  They freeze the training stream, a small model's forward pass and greedy decode, and one training step, so code that
  is removed later can be shown to leave all three unchanged.
- **A new constants format, `uint_frac_masked`, replaces the IEEE-754 format.** The decoder writes no constant values: every
  free parameter is `<constant>`, and only the structural numbers are written, from a fixed vocabulary.
  - Free parameters are the literals SimpliPy's `masking.mask_fittable` masks: coefficients, the orders of
    `bessely` and `besselk`, and the divisor of `mod`.
  - A structural integer in [0, 100] is one token (`<2>`). A structural rational `p/q` in lowest terms with
    2 <= q <= 100 and 1 <= p <= 100 is three tokens, `<frac> <p> <q>`. Any other structural number is `<constant>`,
    and the stream counts it as `n_numerals_out_of_set`.
  - There are no negative integers: SimpliPy's canonical form writes a negative power as the reciprocal of the
    positive one (`pow x1 -2` is `<mul> <div> pow x1 2 </mul>`) and folds a negative Bessel order by symmetry
    (`besselj -1 x1` is `neg besselj 1 x1`), so no structural number it keeps is negative.
  - Examples: `pow x1 2` is written `pow x1 <2>`; `* 2.5 pow x1 1.5` is written
    `<mul> <constant> pow x1 <frac> <3> <2> </mul>`; `besselj 2 x1` keeps its order, and `bessely 1 x1` is written
    `bessely <constant> x1`.
  - A number is spelled from SimpliPy's numeral string read as an exact `Fraction`, never from its float. At decode,
    the tokens become SimpliPy numerals again (`2`, `3/2`); a malformed number (a fraction not in lowest terms, or a
    denominator outside [2, 100]) makes the beam invalid.
  - The tokenizer reads the format from its vocabulary (`Tokenizer.constants_format`); `constants_format` in
    tokenizer.yaml declares it and is checked against it.
  - Under this format the stream never truncates a sequence: one longer than `max_seq_len` stops the stream with an
    error. The format requires the tagged dialect.
  - Helpers: `flash_ansr.utils.numerals`, `serialize_numeral_tokens`, `literal_numerals`.
- **The T8.3 configs: one recipe at four sizes, `v25.0-T8.3-XS`, `-S`, `-M` and `-L`.** M is the former
  `v25.0-T8.3-120M`; XS, S and L take the v25.0-T8-3M, -20M and -1B shapes of release 0.19.1. The sizes differ in the
  model's shape only, and each size's `model.yaml` and `train.yaml` state its trained parameters: 3,878,571 /
  24,414,891 / 124,805,931 / 960,939,691 (an element that receives gradient in training; the embedding rows of
  `<pad>`, `<eos>` and of 45 integer tokens the stream did not write in 71,680 examples are not counted). They take
  the T8.3 recipe on simplipy 0.16 (`acj-4-llm_0.16`, modes strict and permissive) with the `uint_frac_masked` format,
  a decoder window of 512 tokens, zeros for absent inputs, AdaMuon on the dense input projections, and a constant
  learning rate after warm-up for at most 5M steps, the cooldown included. The only task block is the stated
  complexity, a control the caller may give. `erfc` and `harmonic` are drawn at weight 0.01 each.
  - The decoder window is an empirical value, not a bound. SimpliPy 0.16 has no size invariant, so no bound on a
    training sequence's length can be written. The longest of 262,144 training sequences had 94 tokens, and a search
    over legal trees of up to 17 operators found no tagged form above 86 tokens (95 with every wrapper). A longer
    sequence stops the stream; nothing is truncated.
  - The vocabulary holds exactly the tokens the training stream can write, 170 in all: the numbers, `<constant>`,
    the complexity control, the expression wrappers, `<pad>`, `<bos>` and `<eos>`, the tagged dialect's delimiters
    and the engine's operators other than `+ - * / inv max min`, which the tagged dialect writes as bags.
- **The encoder reads absent inputs as zeros, and training data can carry missing values.** The encoder reads every
  input number it is not given (an unused column, an absent error bar, a missing value) as all of its bits at 0, and
  every known number as all of its bits at +-1; the dataset writes those inputs as NaN for it. The released models
  were trained with the earlier encoding (`nan_bits`: unused columns as 0.0, absent bars through NaN's bit pattern).
- `missing_values: {p_instance, rate_min, rate_max}` in the dataset config removes input
  values at random: an instance has missing values with probability `p_instance`, draws a rate log-uniform on
  `[rate_min, rate_max]`, and each shown column then loses each value with a probability drawn uniformly on
  `[0, 2 x rate]`. A value goes missing whole, with its error bars; y is never missing. The stream counts
  `n_missing_instances` and `n_missing_values`.
- `fit()` with a model trained with missing values (`trained_with_missing_values: true`) takes NaN in `X` as a
  missing value: the encoder sees
  it as absent, each candidate is fitted on the rows where y and the variables it reads are present, and `predict`
  returns NaN where such a variable is missing. Rows without y are not shown to the encoder. `inf` in `X` is refused,
  and any other model still refuses any non-finite `X`.
- With missing values, candidates are ranked by one two-part code over every row with a finite y: a candidate's own
  rows under its residual variance, each row it cannot predict under the variance of y. The fit term of the score is
  `coverage * log10(fvu_all)` (`flash_ansr.scoring.ranking_fvu`), and a `pareto` front reads the same quantity: a row
  a candidate cannot predict costs it what it would cost a constant. `Candidate` (and `FitResult.to_dataframe()`, the ledger) carry
  `n_rows`, `coverage` (`n_rows` over the rows with a finite y) and `fvu_all` (the residual mean square over the
  variance of y on all rows); `fvu` stays the FVU on the candidate's own rows. On complete data `coverage` is 1 and
  every score is unchanged, to the bit.
- Evaluating a candidate on `X` (`FlashANSR.predict`, `FitResult.predict`, `Candidate.evaluate`) never hands NaN to
  the expression: a row that misses a variable the expression reads gets NaN without being evaluated. This holds for
  every model.
- `module_grad_norms: true` in train.yaml logs every module's gradient norm before clipping, every step, as
  `grad_norm/<module>` (module paths cut to `module_grad_norm_depth` components, default 3). Off by default.
- A checkpoint whose AdaMuon optimizer state does not fit the run's groups now fails with a message that names the
  grouping before the role rule and the release that builds it.

### Removed
- **Training-time prompt preprocessing.** `preprocess` and `worker_preprocess` in train.yaml, the dataset config's
  `preprocessor` block and `FlashANSRDataset(preprocessor=...)` are refused by name when on and ignored when written
  off; the `preprocess` and `preprocess_in_worker` arguments of `Trainer.run`, `Trainer.run_training` and
  `FlashANSRDataset.iterate` are gone. flash-ansr 0.20.2 already refused `preprocess=True` at the first batch.
  Prompts at inference (`PromptSerializer`, `FlashANSRPreprocessor.serialize_prompt_prefix`) are unchanged.
- **`gradient_checkpointing` in train.yaml.** The trainer never read it; gradient checkpointing is the model option
  `use_checkpointing`. Written `false`, as older configs write it, the key is ignored; `true` is refused by name.
- **The prefix decoder** (`decoder_data_mode: prefix`), which carried the encoder memory in the decoder's own
  sequence instead of cross-attending to it, with its `data_tags`, `prefix_len` and attention-mask path. flash-ansr
  0.20.2 is the last release that builds it.
- **The post-norm blocks** of the encoder and the decoder, and the norm factory `get_norm_layer` with the norm types
  only it built (`OriginalSetNorm`, `SetNormBase`, LayerNorm and identity norms). The encoder builds
  `RMSSetNorm`s and the decoder `RMSNorm`s directly; `MAB`, `ISAB`, `PMA`, `SAB`, `SetTransformer`,
  `TransformerDecoderBlock` and `TransformerDecoder` no longer take norm-type, norm-position, RoPE or data-mode
  arguments.
- **The fresh-run check**: `FRESH_RUN_SETTINGS`, `FRESH_RUN_TRAIN_SETTINGS`, the trainer's refusal of a fresh
  run built without them, and the `legacy_model_settings` / `legacy_train_settings` overrides. Every option it
  covered now has one value (below), so there is nothing left to check. A train config that sets one of the two
  override keys is refused by name.
- **The configuration bundles of earlier releases**: `configs/v24.0-T13`..`T16`, `configs/v25.0-T1`..`T7`,
  `T7-20M`, `T8-{3M,20M,120M,1B}`, `T8.1-{3M,20M,120M}`, `configs/v26.0-3M` and `configs/test_set`, and six test
  configs nothing read (`configs/test/{model,train}_{no_numeric_head,numeric_head,numeric_head_deterministic}.yaml`).
  This release builds none of them. Each is in the repository at tag v0.19.1, where the README's training column
  now links the T8 bundles.
- **Attention options that no model uses.** Exclusive self-attention (`decoder_use_xsa_self_attn`) and the decoder's
  attention output gates (`decoder_self_attn_gate`, `decoder_cross_attn_gate`) are removed. A model config that sets
  one of them to true is refused with a message that names it; flash-ansr 0.20.2 is the last release that builds
  them. Set to false, as older configs write them, the keys are ignored.
- **The value-prediction verbs** `predict_constants`, `predict_y` and `predict_complexity`, and the value
  distributions they returned (`ValueDistribution`, `ComplexityDistribution`).
- **The `emission` option** of the sampling configs and `HybridConfig`, and **the mask modes** it selected
  (`<mask_all>`, `<mask_fittable>`). A model writes one output format: every free parameter a `<constant>`.
- **The IEEE-754 constants format** (`ieee754_bytes_f64`): the `<ieee754>` spans of byte tokens `<b00>`..`<bff>`,
  their codec `flash_ansr.utils.ieee754`, and the stream's `n_dropped_truncation` counter (the remaining format never
  truncates). A tokenizer config that declares the format is refused by name; a vocabulary that carries `<ieee754>`
  is refused when the tokenizer is built and at `FlashANSR.load`, with a message that names the token. The encoder's
  IEEE-754 input bits (`pre_encoder_bits`) are unchanged.
- **`constrain_ieee754`**, the decode-time grammar over `<ieee754>` spans (`flash_ansr.decoding.constrained`).
- **The explicit target dialect** (`target_dialect: explicit`). Training targets are the engine's tagged canonical
  form, the form the `uint_frac_masked` format is defined on; `target_dialect` may be left out or set to `tagged`.
  Results still render in prefix and infix notation.
- **Hypothesized complexity**: `complexity_block.p_hypothesize`, the `<hypothesize>` boundary and
  `complexity_prefix(hypothesize=...)`. The stated complexity stays.
- **The training stream's `predict_y`, residual and mask blocks** (`predict_y_block`, `residual_block`,
  `mask_block`), and the per-point `residual` batch key, which no trainer read.
- A config key or keyword argument for one of these is refused with a message that names it when it is set; written
  false, null or 0, as older configs write them, it is ignored. T8-era models run on flash-ansr 0.19.1 with
  simplipy 0.14.8.

### Fixed
- **The hybrid's PySR gets `rootn` by name.** `rootn` is defined in Julia once per process and passed by its name, like
  the other operators. The warmup fit has a guess, like the hybrid's searches. The operators, the values of `rootn` and
  the search are the same: deterministic searches return the same hall of fame.
- **A fit with an infinite or NaN constant is a failed fit.** A constant can become infinite or NaN where the prediction
  does not show it (`x1 + exp(c)` at `c = -inf` is `x1`), so its loss is finite. Such a candidate counted as fitted, and
  writing it as a formula raised `invalid token "-inf"` and ended the whole `fit()`. It is now sorted last like a restart
  with a NaN loss: another restart with finite constants is used if there is one, otherwise the candidate is listed as
  `FIT_FAILED` in the ledger. Fits with finite constants are unchanged.
- **A data worker that dies no longer stops the stream for ever.** When a worker process was killed (out of memory, a
  crash in native code), the main process did not notice, and the stream waited for its batch without a word. An
  exception while a worker was set up had the same effect. The stream now logs the death (worker, process id, signal,
  batches delivered, deaths so far), starts a new worker with the same configuration and goes on, for training and
  validation streams and for fixed sets. A seeded stream and a fixed set draw the lost batch again; an unseeded stream
  goes on with another one, and the log line names the seed that makes the lost one again (`docs/training.md`). An
  exception in a worker, during its set-up too, stops the stream with its message, as do a panic in Rust code and a
  worker that exits by itself. A stream that is closed tells its workers to end (SIGTERM), and they end without
  finishing their batch; one that has not ended after 5 seconds is killed. Without a death, seeded streams and fixed
  sets give the batches they gave before.
- **SimpliPy pinned to 8cf3804.** `number_form` gives every finite number a form, so a target literal whose numerator
  or denominator is beyond 2^1022 (a subnormal, a value near the float64 maximum, a long mantissa below about
  1e-292) is written by the exact constants format's rule instead of stopping the stream.
- **Ground constants encode as candidates.** `prior.encode_candidate` masked `np.pi` and `np.e` as literal sites
  while `fittable_slots` skips them, so any expression holding one came back as no candidate: the oracle gave no
  prediction for such a law and `prior_sampling` discarded the draw. It now keeps them as symbols, like a training
  target (`write_target`), and writes the same tokens the stream writes. The oracle and `encode_candidate` encode the
  expression as given; for a model trained on the tagged dialect, the caller passes its tagged canonical form.
- **A canonical form keeps its fitted values adjustable.** After a fit under `refine_scope='placeholders'` (the
  constant ladder's variants, and candidates fitted with that scope), `canonicalize_fitted` looked for slots in the
  canonical form, whose literals are all numerals once the fit is realized, and found none. A fitted value, alone or
  merged with a spelled one, then came out as a fixed numeral: the row carried no fitted values, `ndf` under error bars
  counted one degree of freedom too many per such value, and a merge of fitted values was not refit. The written values
  are now the literals the expression spelled at fittable sites, and every other fittable literal of the canonical form
  is a slot. A written value the canon re-spells (`* 1/2 x1` -> `/ x1 2`, `+ x1 -3` -> `- x1 3`) stays written, here
  and in round one of `value_spans`. A fitted value that comes out equal to a written value w up to sign or
  reciprocal (w, -w, 1/w or -1/w, relative tolerance 1e-12) is read as written: it stays verbatim and `ndf` counts it
  as written (for example c = 1 merged with a written 2). Score, constant count, complexity and the realized
  expression do not change.
- **Two spellings of a fit are compared at the size of the targets** (`flash_ansr.scoring.same_predictions`). The
  simplified spelling of a fitted formula takes over the fitted constants only where both predict the same, in
  `canonicalize_fitted` and in the constant ladder: within 1e-12 of the targets' unit
  (`flash_ansr.scoring.error_unit`: the power of two above the largest finite |y|, or above the largest prediction
  where `canonicalize_fitted` gets no targets) plus a relative 1e-9. So `c * (1 - x1)` and `c * (x1 - 1)` are told
  apart at targets near 1e-20 as well as near 1. Where the predictions differ, the ladder fits the spelling as its own
  formula and `canonicalize_fitted` keeps the fitted one.
- **Gradient accumulation trains the whole batch's mean.** With `gradient_accumulation_steps` K > 1, a training
  step took each micro-batch's mean loss and divided by K. A token in micro-batch i then weighed (T / K) / T_i times
  its weight in the full batch, where T_i is the micro-batch's supervised tokens and T the batch's. So tokens in
  micro-batches of short targets counted more. On the test model's ragged batch the accumulated gradient was 0.16 to
  0.18 away from the full batch's (relative L2).
  - Every loss is now normalized by the whole batch's count: supervised tokens for the cross-entropy and the z-loss,
    valid points for the outlier loss. The data-parallel path did that already, and both paths now share it.
  - The logged training losses (`train_ce_loss`, `train_loss`, `train_z_loss`, `train_outlier_loss`) are the batch's
    means. With K > 1 they were the sum of the K micro-batch means, about K times the mean.
  - A step without accumulation is unchanged bit for bit, losses and parameter updates.
- **Gradient accumulation runs under `torch.compile(mode="reduce-overhead")`.** With K > 1 the second micro-batch's
  CUDA-graph replay overwrote the gradients the first had handed over, and torch raised "accessing gradient tensor
  output of CUDAGraphs that has been overwritten". Each gradient now gets its own buffer once per step, before the
  next micro-batch.
- **The logged compute (`total_pflops`) counts the output heads.** The 6·N·D estimate took N from the encoder and
  decoder stacks only, so it left out the next-token head, which runs at every decoder position, and the outlier
  head, which runs at every data point. N is now split by the positions a weight runs on (`flops_parameter_counts`):
  encoder + outlier head per data point, decoder + next-token head per decoder position, and the numeric-channel
  embedding per decoder position in steps whose batch carries a numeric channel. Runs logged before this change
  report less compute than runs logged after it, by the heads' share.
- **The split validation curves (`ce_split/val/...`) are logged without task blocks too**, like their training
  twins (`ce_split/train/...`). They were logged only when the batches carried task segments, so a run without task
  blocks logged `ce_split/train/expression/anchor` with no validation twin.
- **A data worker's own error reaches the training loop.** A worker that failed reported its exception on the result
  queue, and the consumer then failed on the missing `metadata` key instead. The consumer now raises the worker's
  message and traceback.
- **A fitted ratio of constants is refitted as one constant again:** a candidate whose fit folds to a fraction is
  refined with one parameter for it.
  - Under the one-token spelling, a fitted `c1 * x1 / c2` folds to one fraction literal (`* 4/9 x1`).
  - `canonicalize_fitted` read that literal with `float()`, which refuses `4/9`. It treated the failure as a
    symbol slot and kept the two-constant fit, skipping the merge this step exists for. Slots are now read as
    numbers, so the candidate is refitted with one constant.
- **One-token fractions are read as numbers everywhere a number token is read:**
  - the refinement seed;
  - masking;
  - the hybrid's PySR bridge: `literal_value`, and `julia_literal` (`4/9` was a non-literal there);
  - `convert_data.is_number`, which would have taken `3/2` for a variable;
  - the constant count behind `constants_penalty`. `is_constant_token` did not count `4/9`, so a candidate with
    fraction constants was ranked as having fewer constants;
  - the units module.

  All of them use one reader, `flash_ansr.utils.skeleton.numeral_value`. A spelling that `float()` accepts reads as
  before. A fraction reads at its nearest float, rounded once from its exact value. `fraction_float` reads a
  decimal denominator exactly: `1/1.001` was one ulp off as `float(1) / float(1.001)`.
- **The constant ladder spells a rational as one token** (`4/9`, `* 4/9 np.pi`, `/ 7/2 np.pi`), as simplipy now
  writes it. Prices are unchanged, because the certified price canonicalizes either spelling.

## [0.20.2] - 2026-12-06

### Fixed
- **The published v25.0-T8 models need flash-ansr 0.19.1, and the error and the docs now say so.** These models were
  trained with SimpliPy 0.14's rules: their engine, `acj-5-4-llm`, was mined by simplipy 0.14.0. flash-ansr 0.20 uses
  SimpliPy 0.15, which loads only rule files mined by 0.15 or later, so `FlashANSR.load` refused every published
  model, and the 0.20 README quickstart failed at that step. SimpliPy's error suggests loading its 0.15 engine
  instead, which would change the model's answers.
  - `FlashANSRModel.from_config`, and with it `FlashANSR.load`, now raises an `IncompatibleArtifactError` that keeps
    SimpliPy's reason and adds the install that loads these models:
    `pip install "flash-ansr==0.19.1" "simplipy==0.14.8"`. simplipy 0.14.8 is the 0.14 line's security release.
  - The README, Getting Started, the docs index and the hybrid guide say the same. The quickstart runs unchanged with
    that install.
  - Models for flash-ansr 0.20 are coming soon.

## [0.20.1] - 2026-12-05

### Fixed
- **A fitted candidate whose canonical form merges constants is fitted again as that form.** When the fitted
  constants let SimpliPy collapse a candidate to a form with fewer constants (`x1 / (c1 * c2 * c3 * x2)` ->
  `c * x1 / x2`), the emitted candidate carried the merged values from the longer form's fit, wherever that fit had
  stopped. Constants that enter only through their product make a degenerate fit, which can stop far from the
  optimum: on Coulomb's law the three-constant product stops at an FVU near 2 from every start tried, while the
  one-constant form fits it exactly. `canonicalize_fitted` now takes the targets and the candidate's refine
  settings (`y`, `method`, `p0_noise`, `p0_noise_kwargs`, `n_restarts`, `seed`). After a merge, it fits the
  canonical form twice, once warm from the merged values and once with the candidate's restart search, and keeps
  the lowest loss of those two fits and the carried one. So a merge never makes a fit worse.
  - The refine worker takes the candidate's loss, FVU and score after this step.
  - The hybrid's PySR candidates take the same path.
  - A collapse that keeps or grows the number of constants carries its fit as before.
  - So does the canonical spelling of the constant ladder's winning variant, which was chosen on its own fit.
  - With a seed, the refit is reproducible and leaves numpy's global stream where it was.

## [0.20.0] - 2026-12-04

### Changed (SimpliPy 0.15)

- **Requires SimpliPy 0.15.1 and symbolic-data 0.19** (`simplipy>=0.15.1,<0.16`; 0.15.1 finds the fittable constants
  of a formula written with a defined function such as `sqrt` or `logn`). SimpliPy 0.15 refuses every pre-0.15 rule file: the test
  configs and fixtures move to `acj-4-llm_0.15` (from `acj-4` / `acj-4-3`) and `acj-5-4-llm_0.15` (from `acj-5-4-llm`); the
  rule-free `base` engine still loads. The historical run configs keep the engines their models were trained with.
- **The description length** is `complexity(e, certified=True, mode=Mode.f64)`: 0.15 dropped `canon=`, and f64 prices
  in its own canonical reading (the old default canon). The values move with 0.15's prices; the ranking's currency is
  not comparable across the bump.
- **The Bessel order is a typed literal** (`TYPED_ROLES` adds `masking.Role.ORDER`, as SimpliPy 0.15 types it).
- **A training vocabulary must cover every engine operator** (and, in the tagged dialect, the `<max>`/`<min>` bags of
  an engine with max/min): simplification can produce an operator the catalog never samples, and an unknown target
  token used to kill a data worker mid-stream. `FlashANSRDataset` refuses such a tokenizer at construction, by name.
  The test tokenizer gains SimpliPy 0.15's 13 operators and `rootn`; T8.3's gains the `<max>`/`<min>` delimiters.
- `explicit_constant_placeholders` lost `convert_numbers_to_constant=`: refinement drops the keyword (no change), and
  `convert_data` spells out the digit-only conversion it relied on.
- Two 0.14-migration specimens are a strict xfail until re-pinned on 0.15's canonical form.

### Changed
- **`SoftmaxSamplingConfig.max_len` defaults to the model's own limit.** The default was 64 tokens (prompt
  included), and a draw that had not ended by then was cut off and failed validity. On T8-120M (its step-1.2M
  checkpoint, 4,096 draws on 8 training-prior problems) 21 % of the draws are longer than 64 tokens (median 50, 99.9 %
  105, none above 128), so the default silently discarded about a fifth of them. `max_len=None` (the new default)
  decodes up to `decoder_max_seq_len` (256 for the T8 models); both decoders stop once every row has ended, so the
  cost is the time the genuinely long draws take. Pass an integer to keep a fixed cap.

### Fixed
- **The refiner fits a formula written with a defined function** (`sqrt`, `logn`, `cot`, ...). It compiled
  through `prefix_to_infix(..., realization=True)`, which leaves a defined head an unknown name, so every fit of
  such a formula (a ground truth as its authors wrote it) failed as unrealizable. `Refiner` now compiles through
  SimpliPy's `as_code`, which runs each defined function as its definition; for an expression without one the
  compiled function is value-identical. Model vocabularies carry no defined head, so model candidates are unaffected.
- **A one-token fraction is read as its nearest float.** The literal values of a training target (its ieee754 spans)
  and the refinement seeds read an exact rational `p/q` as `float(p) / float(q)`, three roundings that land an ulp or
  two off once `p` or `q` leaves 53 bits: `673107593011939307760027002528/810572757194796821120128085049` gave
  `0.8304098392615704` where the fraction's nearest float is `0.8304098392615706`. Both now read
  `float(Fraction(p, q))` (`flash_ansr.utils.skeleton.fraction_float`). A target literal whose value is beyond float
  range raises `NonFiniteExpressionError` instead of entering the target as `inf` or `nan`; the refinement seeds
  keep such a value as `inf`, as before.
- **From 4,096 draws up, candidates that differ only in their numbers are no longer merged.** Duplicate draws are
  removed by a key, the canonical form of the expression with its numbers kept (since 0.16.0), so `x1 ** 2` and
  `x1 ** 3` stay two candidates. From `_SIMPLIFY_PARALLEL_THRESHOLD` (4,096) draws up the keys are computed in a
  worker pool, and that worker still masked the numbers, so such draws collapsed into one and only the first was
  refined. The worker now calls `simplify_realized`, the serial path's own function, and the two paths give the same
  keys again. The candidates themselves always kept their numbers. Measured on T8-20M at 4,096 draws (49 problems of
  srbf's timing subset): 45 problems lost candidates, 1.1 % of the distinct candidates in all (at most 5.9 % on one
  problem). Results at 4,096 draws or more from earlier versions refined slightly fewer candidates.

## [0.19.1] - 2026-09-29

### Fixed
- **The hybrid's PySR stage no longer converts its hall of fame to sympy.** At the end of every fit, PySR turns each
  hall-of-fame entry into a sympy expression and a numpy function built from it. The hybrid never used them: it parses
  and evaluates the equation strings with its own engine. The conversion has no time bound. On 2026-09-29 a
  hall of fame holding a 25-deep `tanh`/`sinh` chain kept one fit busy for more than 8 hours after an
  11-second search. `create_model` now passes PySR an expression spec that builds no exports
  (`flash_ansr.hybrid.pysr_spec.NoExportExpressionSpec`; an `expression_spec` in the PySR settings still wins). The
  search, the hall of fame, PySR's own pick and the hybrid's ranking are unchanged. A deterministic search gives the
  same hall of fame and pick with and without the exports. When PySR's pick stands because nothing could be priced,
  its curves now come from the engine instead of PySR's `predict`. `run_pysr` no longer takes `X_val` and returns no
  curves. Fits are faster by the conversion time they no longer pay, so hybrid timings measured with 0.19.0 do not
  carry over.

## [0.19.0] - 2026-09-26

### Added
- **`flash_ansr.hybrid`: Flash-ANSR + PySR.** `HybridRegressor(model)` lets the best `k_seeds` Flash-ANSR candidates
  seed PySR's populations, prices PySR's hall of fame the way Flash-ANSR prices its own candidates (refit with the
  Refiner, re-spelled by the constant ladder, the certified MDL, the ranking's score) and lets Flash-ANSR's ranking
  pick from the combined pool. `fit(X, y, draws=, niterations=)` returns a `HybridFitResult` (a `FitResult` whose
  `HybridCandidate`s carry their `source`), by default at the r* = 0.5 pairing `R_STAR_LADDER` (1024 draws : 64
  iterations; draws alone take their pair). `solve` is the evaluation path benchmark harnesses drive: a record, by
  work or by the clock (`HybridConfig(budget_s=, ratio=)`), with a per-problem generation cache across a ladder or a
  sweep. Moved from the separate `flash-ansr-hybrid` package (0.2.1); `solve` returns exactly what its `fit`
  returned (identity-checked on a real model). PySR is the optional extra `flash-ansr[pysr]` (pysr 2.4.0).
- **A fresh training run must carry every fix whose default is legacy.** `FRESH_RUN_SETTINGS`
  (`flash_ansr.model.flash_ansr_model`) lists them with the value a new model needs:
  `encoder_mask_query_norms: true`, `sanitize_input_num: true`, `head_fp32: true`,
  `pre_encoder_bits: 64`. A fresh `Trainer.run` (no `resume_from`, no `resume_step`) reads them off
  the built model (`FlashANSRModel.fresh_run_deviations()`) and refuses to start when one is missing, unless the
  trainer config names the key under `legacy_model_settings` with a reason. Loading is unchanged:
  checkpoints without the keys keep their legacy behaviour. A test fails on any key `from_config`
  reads with a default that is neither registered nor listed as a plain default.
- **`configs/v25.0-T8.1-{3M,20M,120M}`**: the v25.0-T8 configs with `encoder_mask_query_norms` and
  `sanitize_input_num` on. The v25.0-T8 series was trained with both at their legacy defaults: the
  encoder's self-refinement set norms averaged over the zero rows every training batch pads a set
  with (valid rows inflated by sqrt(1024/n)), which inference never adds.

### Changed
- `configs/test/model.yaml` states the fresh-run settings, so the suite trains what a new model is.

## [0.18.0] - 2026-09-16

The default ranking is the two-part code (chosen from the n-scaled score study:
92 cells on a disjoint validation substrate, 804 laws, T8 models; recovery up at every noisy
support size, +4 pp at 512 points with 5 % noise, fit within a fraction of a decade elsewhere).

### Changed
- **`ranking="mdl"` is the two-part code** `(n/2) * log2(FVU) + bits`: the data coded under the
  candidate's residual variance plus the refined expression's description length, `n` the fit's
  finite support points. On the score scale that is `log10(FVU) + bits * 2 / (n * log2(10))`: the
  per-bit weight FALLS with the support size (more data buys more complexity) instead of the fixed
  `1e-2` decades per bit of 0.14-0.17 (equal at n = 60). `mdl_strength=1e-2`
  (`flash_ansr.scoring.MDL_STRENGTH_S0`) reproduces the old ranking exactly.
- `RankingConfig.weights_for(n_points)` replaces `effective_weights` wherever the ranking meets a
  fit; `effective_weights` still serves the size-independent rankings and raises for the two-part
  code. `order_rows(rows, ranking, n_points=...)`. `RankingConfig.as_dict()` records the two-part
  code as `mdl_strength: None`.
- `FitResult.n_points` (the finite support size the ranking saw) is stored and used by `rerank`;
  the saved-result format is 4 (a 0.17 file is refused rather than misread).
- `flash_ansr.scoring.MDL_STRENGTH_DEFAULT` is gone (`MDL_STRENGTH_S0` names the old fixed weight);
  `two_part_strength(n_points)` is the new weight.

## [0.17.0] - 2026-09-14

One verb, one result, one place for every knob. The estimator's
policy -- the sampler, the refiner, the ranking, the compute -- is fixed at construction in four
config objects; a call to `fit` carries only the problem and the question; `fit` returns the
result and keeps it. Every heavy consumer already spoke the functional API, so the stateful
surface became sugar over the result object and the second result representation went away.

### Changed
- **`fit(X, y, variable_names='auto', *, draws=None, complexity=None, seed=None, on_empty='return',
  verbose=False) -> FitResult`.** One verb: draw, refine, rank. It returns the result and keeps it
  as `model.result_`; `predict(X, rank=0)`, `get_expression(rank=0, ...)` and the `results`
  DataFrame are views of it. `draws=` overrides the search budget for this call (the one policy
  knob a caller changes per problem: ladders, clocks, a user trading time for quality); `seed=`
  seeds the draw (the prior sampler's stream; torch's generators for softmax sampling, saved and
  restored, best-effort on a GPU) AND the constant refinement; `on_empty` says whether an empty
  result is returned with its ledger (default) or raises `ConvergenceError`. A candidate whose
  refinement fails is never an error: it is a `FIT_FAILED` row of the ledger.
- **`FitResult` is the only state** (was `InferenceResult`): score-sorted `candidates`, the full
  classified `ledger`, `generation_time` / `refinement_time`, the `ranking` that ordered it,
  `n_variables`, `variable_mapping`, `draws`. Plain data (no refiner, no lambda): `save(path)` /
  `FitResult.load(path, engine=)`, `predict(X, rank)`, `get_expression(rank, ...)`,
  `to_dataframe()`, and `rerank(ranking, **knobs)` -> a NEW result under another ranking without a
  refit, through the same ordering function the live run used (`flash_ansr.scoring.order_rows`),
  so an offline re-rank reproduces the live order bit for bit. `Candidate` gains `slots` (the
  refined token positions) and `evaluate(X, engine)`, and loses `y_pred` / `y_pred_val`: a caller
  evaluates what it needs, when it needs it, and the memory cap `top_k` enforced is gone with it.
- **The estimator's policy in config objects.** `FlashANSR.load(directory, *, generation_config,
  refine, ranking, compute)` and the constructor take `RefineConfig` (method, `n_restarts`,
  `p0_noise`, `p0_noise_kwargs`, `scope`, `typed_spans`, `constant_ladder`,
  `prune_constant_budget`, `numpy_errors`), a ranking (`'mdl'`, or `{'mode': ..., <its knobs>}`, or
  a `RankingConfig`) and `ComputeConfig` (`device`, `workers`, `persistent_pool`), each also as a
  plain mapping. The twenty flat keywords `load` and `__init__` spelled twice are gone.
- **`choices` is `draws`** everywhere: `SoftmaxSamplingConfig(draws=1024)`,
  `PriorSamplingConfig(draws=1024)`, `fit(draws=)`, `FlashANSRModel.sample_top_kp(draws=)`,
  `PriorSampler.draw(draws)`. The number of expressions drawn from the model's distribution for a
  problem -- the search budget -- said what it was in every conversation and nowhere in the code.
- **`emission` is a sampling policy**: `SoftmaxSamplingConfig(emission='fittable' | 'skeleton' |
  'constants')`, no longer a per-call argument. The prior sampler needs none.
- **The unconditioned decode is `SoftmaxSamplingConfig(guidance_weight=0.0)`**; the per-call
  `conditioned=` spelled the same axis a second time. Refused at load on a checkpoint without a
  null memory.
- **`generate(X, y, variable_names='auto', *, draws=None, complexity=None, seed=None, verbose=False)
  -> Generation`** is the public generation phase (was the private `_fit_generate`): the raw draws
  as token ids with their log-likelihoods, the support set as read, the encoder memory and the
  prompt. The tensor-level sampler dispatch is `_sample`.
- **The auxiliary heads are private**: `_predict_y`, `_predict_constants`, `_predict_complexity`,
  `_score_outliers` -- secondary, experimental surfaces for now.

### Removed
- `infer` (it is `fit`), `compile_results` (`result.rerank`), `save_results` / `load_results`
  (`result.save` / `FitResult.load`), `ranking_config()` (`model.ranking.as_dict()`), the
  `nth_best_beam` / `nth_best_constants` axes (`rank`), `converge_error` (`on_empty`, and the
  ledger), `refine_seed` (`seed`), `X_val` / `predict_val` / `top_k` (`Candidate.evaluate`),
  `PriorSamplingConfig.seed` (`fit(seed=)`), the flat `refiner_*` / `ranking_*` / `n_restarts` /
  `refiner_workers` / `device` / `persistent_refine_pool` keywords of `load` and `__init__`.

### Fixed
- **The unconditioned decode runs again.** It expanded the learned `null_memory` over the SUPPORT
  POINTS -- the fit path's data tensor is `(points, features)`, so its leading dimension is the
  support size, not a batch -- and the decoder's cross-attention refused every call with more than
  one data point in 0.16.1. The null memory now reaches the sampler as a batch of one. Regression
  test `tests/test_unconditioned_fit.py`.

### Docs
- README, `docs/index.md`, `docs/getting_started.md`, `docs/faq.md`, `docs/api.md` and
  `demo.ipynb` on the 0.17 surface; the v25.0-T8 series (`-3M`, `-20M`, `-120M`, public on the
  Hub) is the reference, with the 20M in the quick start.

## [0.16.1] - 2026-09-12

### Fixed
- **The ladder child of a thawed duplicate keeps its `typed_thaw` mark.** `_thawed_variants` set the
  mark on the duplicate's result after `_fit_one_candidate` returned, but the constant ladder clones
  the result inside that call, so the ladder's re-spelling of a thawed duplicate came out with
  `typed_thaw=None` and `typed_frozen=0` -- indistinguishable from a plain candidate's child. No fit,
  score or emitted answer changes; only the provenance column did, and every attribution read from it
  was wrong: "the thawed duplicate wins rank 0 on 1 of 60" was 26 of 60 with lineage read from the raw
  beams. The mark now travels in the duplicate's payload.

## [0.16.0] - 2026-09-12

### Fixed
- **Post-processing no longer rewrites the candidate the model emitted.** `_postprocess_sampled`
  used ONE representation for two incompatible jobs: a lossy dedup key and the candidate payload.
  Because the payload had to round-trip through token ids, and a v24 vocabulary has no numeral
  tokens, the key's `mask_all` was forced onto the candidate. The branch read:

      if span_values is not None:  keep the emitted sequence
      else:                        re-encode from simplify_and_mask(...)

  and `span_values` was withheld whenever the beam already contained a bare `<constant>` -- which is
  true of every MIXED emission, a masked fittable constant beside a spelled `<ieee754>` span. That is
  exactly the shape `<mask_fittable>` trains the model to produce, so the correct emission was
  classified as unsound and flattened.

  Measured on v25.0-T8-20M under `fittable` emission, 1,024 raw draws on `y = (x - 0.3)**2`: **624 of
  1,024 raw samples were mixed** (71.7 % of the valid candidates across four problems) and **none
  survived** -- they arrived in the pool as all-masked rows, so every predicted `pow` exponent was
  discarded and refit. The rewrite also merged distinct hypotheses: once flattened, a beam predicting
  `x**2` and one predicting `x**3` of the same shape share a dedup key. After the fix, 610 of the 624
  survive (the rest to ordinary dedup) and the all-masked count stops inflating from 193 to 784.
  The training data was never at fault: the streaming worker's `mask_fittable` targets are genuinely
  mixed (`masked masked SPELLED`), and the model reproduces them.

  The separation now: **the key may be lossy, the payload may not.**
  - An `<ieee754>` span is realized as the LITERAL it spells (`map_ieee754_spans` +
    `realize_slot_values`), not as a `<constant>`. simplipy cannot parse raw byte tokens, which is why
    spans must be rewritten at all -- but it reads `2.0` perfectly well, so deleting the value was
    never necessary. The expression then states by itself which sites are the model's and which are
    the refiner's, and `refinement_slots` under `refine_scope='fittable'` keeps a spelled exponent
    verbatim and frees a spelled coefficient. No side-channel of values to keep aligned.
  - The dedup key is the canonical form of that expression (`simplify_realized`), numbers included.
  - The forwarded sequence is always the one the model emitted, so `raw_beam` is honest provenance
    rather than sometimes a re-encoding. Nothing is re-encoded, so the unencodable-drop path -- a
    canonical form carrying a bare numeral that the vocabulary cannot spell -- is gone with it.
  - Integer-factor sugar states a KNOWN number: `mult4` expands to `* 4`, not `* <constant>`.

  This changes the candidate pool of every run under `fittable` emission. Numbers measured before it
  are not comparable.

- **The constant ladder's winning variant is canonicalized (#163).** The ladder MINTS collapses: it
  re-spells two near-equal fitted constants to exactly equal, so `c * x / c` cancels, or a near-zero to
  exactly `0`, so `0 * x` vanishes. It runs AFTER `canonicalize_fitted`, so nothing re-simplified what
  it created. The certified price was never wrong -- the pricer canonicalizes internally -- so the row
  scored correctly while the EMITTED answer carried junk: `(x - 0.3)**2` was returned as
  `pow(x + atan(1/(-(0 * x) - 3.2327)), 2)` and `exp(-(x - 3.4)**2)` as
  `exp(0 * x - pow(x + asinh(0 * x - 14.965), 2))`, both priced at their law's own MDL. Measured on
  Appendix A: 2 of 25 emitted answers were not in canonical form before this change, 3 of 25 after the
  post-processing fix -- a low rate that happened to land on the flagship recoveries.
  `respell_result` now canonicalizes the variant it is about to return and re-takes the score (fvu and
  MDL are unchanged by construction; the length metrics are not).

- **The scalar tie-break prefers the shorter EMITTED expression.** `score` floors FVU at 2.22e-16, so
  every machine-precision fit of one function scores byte-identically, and `mdl` is priced on the
  CANONICAL form, so it cannot separate two spellings of one law either. Exact ties among correct
  answers are therefore the normal case, and the remaining key resolved them by ASCII on the token
  tuple -- arbitrary with respect to quality. On `(x - 0.3)**2` the pool held `pow - x1 0.3 2`
  (5 tokens, FVU 0) and `pow - x1 / 1.9715e16 6.5718e16 2` (7 tokens, FVU 2e-33) at the identical
  score -15.457710, and the ratio was printed because `'/'` is chr(47) against `'0'` at chr(48).
  Length now comes before the token tuple: structural and parameter-free (no arbitrary tie-break
  constants), and it is this project's own thesis applied to its output.
  It can only reorder EXACT ties -- verified across all 12 cells of the frozen penalty grid that no
  row moves past a better-scoring one -- so no fit, recovery or exactness metric can move; only which
  spelling is surfaced. The frozen 0.13.0 golden now compares order UP TO ties (everything it
  protected is still checked: a row crossing a score boundary, a ULP of score drift, a dropped row)
  and additionally asserts shortest-first within a tie.

- **The constant ladder is seeded on the inline path.** It refits variants, so it consumes the RNG,
  and it ran after the refine worker had already restored the seeded block -- making it the one
  irreproducible stage of a fit. Measured: two identical runs over one candidate pool agreed on every
  FIT row and differed on **4,729 ladder rows**. The pool-bound path (`_respell_candidate_worker`) has
  always seeded it; the two now agree.

### Added
- **`refiner_typed_spans`: what happens to a literal the model predicted in a TYPED position** (a
  `pow` exponent, a `rootn` index -- the ones whose value fixes the DOMAIN rather than the magnitude).
  With the emission preserved, `refine_scope='fittable'` already keeps such a literal verbatim, so the
  setting names that behaviour and adds the arms around it:
  `'freeze'` (the predicted typed literal stays verbatim) -- **`'freeze_then_free'` (the default)**,
  which additionally refits a DUPLICATE of the candidate with the typed literals thawed, seeded at the
  predicted exponent and at the frozen round's optimum, so both stand in the pool and the ranking
  decides -- `'refine'`, which thaws them before the first fit (the pre-fix behaviour, kept as a
  control arm) -- `'combinations'`, one duplicate per subset (implemented and unit-tested, deferred:
  no run has used it).

  Why freezing is not a ranking nicety: on `y = (x - 0.7)**2` sampled across the shift, the exponent
  held at 2 reproduces the data (FVU 4.6e-33) from eight random restarts, while a free exponent
  **loses the candidate entirely** -- the first finite-difference step off the even integer makes
  `negative ** non-integer` nan on every point below the shift, and every restart fails, from random
  seeds and from a nearly-correct `(0.5, 2.0)` alike. Freezing is right where the prediction is an
  exact integer, which is 99.6 % of the 24,238 spelled typed literals measured on the T8-20M pools
  (`2.0` alone is 61.6 %); the duplicate is the insurance for the rest, where a power law's exponent
  is a genuine float. The duplicate travels the identical path as the draw (same handshake, same
  canonicalization, same pricer, same constant ladder) and never replaces its parent. Rows carry
  `typed_frozen` and `typed_thaw`. `refiner_scope='all'` frees every literal anyway, so it coerces the
  policy to `'refine'` rather than refusing one. The candidate ledger keys a typed-span duplicate as a
  row of its own (it shares its parent's beam, like a constant-ladder variant), so the ledger still
  covers every candidate.

## [0.15.2] - 2026-09-11

### Fixed
- **A fitted candidate is emitted in canonical form.** Generation simplifies the skeleton, where
  `tanh(x)^c1 / tanh(x)^c2` cannot cancel; the refiner then fits both constants to 2, the certified
  price canonicalizes the realized expression to `exp(-x^2)` and prices it so, but the emitted
  expression stayed the skeleton with the numbers filled in -- the same score, the longer spelling,
  and among equal scores the token tie-break could put the longer one first (`y = 1.2` came out as a
  nine-constant expression whose `x / (... / log(1.0))` term is zero). Measured on the T8-20M r-sweep
  readings: 15 % of the emitted answers longer than their canonical form, 2.5 % of the rows an exact
  recovery hidden by it. The refine worker now runs `canonicalize_fitted` on every fitted candidate:
  the realized expression is simplified and, when the canonical form is strictly shorter, its fittable
  literals are re-abstracted into slots under the fit's scope (a fitted exponent that folded to `2`
  becomes the typed literal), the values carried as the one fit and the prediction verified unchanged.
  A canon that only re-spells a constant (`* 1.5 sin x1` -> `/ * 3 sin x1 2`) is not taken -- that is
  the ladder's business. The result carries `expression_as_fitted` when it was canonicalized; the ladder
  starts from the canonical form. Scores and prices are unchanged (the price was the class price
  already); the spelling of the answer is.


## [0.15.1] - 2026-09-11

### Changed
- `price_realized` and `respell_result` (the MDL price of a realized expression and the constant-ladder
  pass on one fitted result) are public names in `flash_ansr.flash_ansr`: a candidate fitted outside the
  generation loop -- another method's expression joining the pool -- goes through the same pass. The
  private spellings remain as aliases.

## [0.15.0] - 2026-09-10

### Added
- **The prefix decoder (`decoder_data_mode: prefix`), an evaluated, default-off option.** The set transformer's
  memory becomes a prefix of the decoder's own sequence instead of the target of cross-attention:
  the internal layout is `<bos> <data> m_1 .. m_S </data> <expression> ... </expression> <eos>`, the
  block `<bos> <data> m_1 .. m_S </data>` attends bidirectionally within itself (the data is a set,
  every slot may read every other), the expression tokens attend causally to everything before them,
  and the decoder blocks carry no cross-attention sublayer. The two tags are learned vectors inside
  the decoder (`TransformerDecoder.data_tags`), not vocabulary entries, so the sampler cannot emit
  them and the head carries no dead rows; the memory passes through `data_proj` (identity when the
  widths agree) and `data_norm` (`decoder_data_norm`, default `rms`) before it enters the sequence.
  The caller's contract is unchanged: one logit row per input token, the state at `</data>`
  standing in for `<bos>`'s, so the trainer, the tasks and both sampling paths run as before. The
  dynamic KV cache holds the prefix from the prefill on (a block without cross-attention returns a
  zero-length cross K/V pair so every cache consumer keeps its shape), the static cache is sized
  for the tokens plus the prefix and `forward_static` writes at `position + prefix_len`, the rotary
  table covers `decoder_max_seq_len + S + 2` positions, and the null memory of an optional-condition
  model takes the data slots for unconditioned rows. `decoder_data_mode` defaults to
  `cross_attention`, so every v25 checkpoint loads unchanged; the cross-attention config keys are
  required only in that mode. `configs/v26.0-3M/`: the 3M shape of v25.0-T7 on the prefix decoder
  with the T8 recipe (AdaMuon, z-loss 1e-4, float32 head, no pre-logits LayerNorm, 1.5M steps), and
  `configs/v25.0-T8-3M/`, its cross-attention control: the same files with the data path switched,
  so the two runs compare the decoders and nothing else. The pair was trained and read at 100k
  matched steps: cross-attention leads on loss per step, on FastSRB recovery (37.5 % vs 31.7 % numeric,
  10.0 % vs 7.5 % exact; per FLOP a tie) and on inference memory (the prefix costs 1.8x the KV cache per
  candidate row), so cross-attention stays the architecture of every model; the prefix mode remains
  in the code, tested, as an option only.
- **One prefill per problem in the sampler.** Every candidate row of a problem starts from the same
  token prefix, numeric channel and encoder memory, so both decode paths now prefill a single row and
  broadcast its logits and K/V over the rows (`FlashANSRModel._shared_prefill` / `_expand_prefill`;
  rows that differ or a per-row memory fall back to the per-row prefill; the guided path is unchanged).
  This is what lets the prefix decoder's 130 data positions cost once per problem instead of once per
  candidate: generation at 1,024 candidates on an RTX 2070 drops from 4.03 s to 3.79 s per problem for
  the prefix decoder (the cross-attention decoder: 3.60 s to 3.49 s), greedy sequences unchanged.
- **Constant re-spelling after the fit (`constant_ladder`, ON by default; `False` turns it off).** The MDL ranking prices constant
  precision (a 17-digit float ~62 bits, an integer ~6), but the pool only ever carried the refiner's
  floats, so the ranking could never choose the cheaper spelling. On the whole srbf suite at 16,384
  candidates, 19% of the numerically recovered answers were the law hidden behind a `1.0 *`, an
  `x^1.0`, an `x^0.5` for `rootn x 2`, or a `-1.0 *`. With `constant_ladder` set (`True` or a
  mapping; `None`/`False` keeps the pre-ladder behaviour byte for byte), the refinement offers every fitted
  constant a closed-form menu of spellings -- the nearest integer, the continued-fraction convergents
  up to a denominator of 1000, but only the SURPRISING ones (`fraction_surprise`, default
  'denominator': a convergent p/q is offered when it is closer to the value than 1/q^2 by a factor of
  at least q, i.e. |x - p/q| <= 1/q^3, the next partial quotient of the continued fraction; a number
  sets a fixed factor, None offers every convergent; the same test gates the pi/e families; without
  it an arbitrary constant inside a loose fit is spelled as a fraction like 248/167 most of the
  time), roundings to a configurable list of significant digits (default 1 to 8),
  small rational multiples of pi and e and their reciprocals, and zero -- within a radius the fit's own
  curvature derives. Every fitted candidate is re-spelled, so the fit-quality / MDL Pareto front of the
  pool stays intact; the optional POOL BOUND (`pool_bound: true`) runs the ladder after the fits over
  the candidates in score order and skips every candidate whose score with its MDL cut to nothing and
  its fit improved by `max_decades` still trails the running best (on the stored 3M pools 23% of the
  candidates are tried, the returned answer differs on 1.6% of problems, numeric recovery moves by
  0.04 pp) for time-budgeted runs where only the returned answer matters. Live cost on FastSRB at 1,024
  candidates with 6 refine workers: +14% of the fit time for the exhaustive pass (+9% bounded); exact
  symbolic recovery 5.8% -> 12.5% at unchanged numeric recovery. The curvature derives the radius
  (`flash_ansr.spelling.FitCurvature`: the Schur complement of the Gauss-Newton normal matrix, so a
  redundant constant is free and a precisely determined one is offered only spellings the data cannot
  distinguish from it). The best predicted spellings are frozen as literals, the remaining constants
  re-fitted warm under `refine_scope='placeholders'`, and the re-spelled candidate enters the pool
  beside its parent only if its real score beats the parent's (a tie is the canonical spelling of an
  exactly fitted value and replaces the parent). Variants are canonicalized by simplipy, deduplicated
  on their expression, carry `Candidate.spelling` / `Result['spelling']` (`c0=/ 3 2;c2=0`, rounds
  joined by ` | `), and get their own ledger rows with `CandidateLedger.parent` pointing at the beam
  they came from. A variant of a parent that reads the data never collapses into a bare number.
  Measured on the fastsrb substrate pools (T7 @ 1M, ~500 fitted candidates per problem): about
  1.6 verifying re-fits per candidate.

- **A faster training step, same arithmetic.** Profiled on an H200 (2026-09-08), the AdaMuon step
  cost more GPU time than the model's forward and backward (85 ms of a 173 ms step at 20M, 167 of
  291 ms at 120M) and the per-step metrics issued a couple of hundred host synchronisations. The
  optimizer now runs its momentum, sign, second-moment and AdamW updates as foreach kernels, the
  Newton-Schulz iteration once per distinct shape on the stacked matrices
  (`newton_schulz_orthogonalize_batched`), and keeps the RMS-aligning scale on the device; the
  per-matrix reference arithmetic is unchanged (tests compare the two). The trainer accumulates
  every per-step scalar on the device and reads them all back in one transfer, the z-loss, the
  logit-scale alarms, the per-task and split cross-entropies and the outlier loss are masked
  reductions instead of boolean-index subsets, the finiteness check moved to the gradient norm
  (before the optimizer applies it), and the every-parameter zero-loss is taken only when
  `wandb.watch` logs gradients. The collate pads every field on the host and moves it to the device
  in one copy (it moved each sequence separately: about a thousand small copies and as many syncs
  per step), and the per-item constants stay on the host. Checkpoints, state dicts and the logged
  keys are unchanged.
- **`head_fp32`** (model config, default on): the next-token head -- its MLP and the logit
  projection -- runs outside autocast in float32 under mixed-precision training, so the logits the
  cross-entropy, the z-loss and the sampler see carry float32 resolution instead of bf16's (a bf16
  logit near 24 is rounded to 0.125). Compute-only: no parameters change and every checkpoint loads
  under either setting; `head_fp32: false` restores the ambient autocast dtype. Every model from
  v25.0-T8-120M on trains with it.
- `configs/v25.0-T8-120M`: the T8 recipe at the 120M point of the v23 size ladder (encoder 640-d,
  10 heads, 5 ISAB + 5 SAB; decoder 640-d, 10 heads, 10 layers; FFN 1920), `head_fp32: true`.
- **The prior baseline** (`generation_config: {method: prior_sampling}`, `PriorSamplingConfig`).
  Candidates are drawn from the training prior -- the generative catalog the checkpoint trained on,
  `catalog_train.yaml` beside it or a `catalog` spec -- instead of the decoder, and go through the
  unchanged refinement, ranking and candidate ledger: "propose from the prior, fit to the data", the
  control that measures what the posterior is worth. A draw takes the training stream's own path
  (positional literal masking, the fittable-slot policy, ieee754 spelling of structural literals,
  the tokenizer), so it is what a target for that draw would have been. `match_variables` (default)
  conditions the draws on the problem's number of input columns, the one thing every regressor is
  told, by relabeling onto a random injection and rejecting wider draws; `decontaminate` keeps the
  benchmark holdout (the training distribution); a draw carries no log-probability, and a ranking
  that weights `neg_log_prob` is refused. `FlashANSR.load` records `model_directory`;
  `generate` takes `n_active_variables`.
- **AdaMuon** (`optimizer: {name: AdaMuon}` in train.yaml; Si, Zhang, Shen 2025, arXiv:2507.11005).
  The hidden weight matrices take the sign-stabilized, orthogonalized, variance-normalized and
  RMS-aligned update; embeddings, the heads' final projections and every bias or norm gain stay
  on AdamW, all inside one optimizer so the schedule, checkpoints and resume are unchanged. The
  model declares its parameter roles (`FlashANSRModel.parameter_roles`); an unplaceable
  parameter is an error. The RMS alignment makes the AdamW learning-rate schedule the right
  schedule for the Muon groups too. `kwargs`: `lr`, `weight_decay` (Muon groups, 0.1),
  `adam_weight_decay` (embeddings and projections, 0.01), `momentum`, `nesterov`, `ns_steps`,
  `eps`, `betas`, `adam_eps`.
- **z-loss is back as a documented loss term** (`z_loss_weight`, PaLM's log² Z in fp32; 0.0 off).
  The v25.0-T7-20M run showed that `head_pre_logits_norm` moves the loss-flat logit-offset drift
  into the norm's own gain and bias instead of removing it (mean |logit| 34 → 1,881, the bf16 head
  then costs up to 74 % extra loss); the z-loss gives that direction a restoring gradient.
- **Logit-scale metrics** every step: `train_log_z`, `train_logit_absmean`, `head_row_norm_max`
  and their validation twins, the early alarm for the drift above (it is visible hundreds of
  thousands of steps before any loss moves).
- **`configs/v25.0-T8-20M`**: the T7-20M recipe with AdaMuon, `z_loss_weight: 1e-4` and no
  pre-logits LayerNorm.

## [0.14.0] - 2026-09-05

The first release of the third model generation. Constants are binary64 values spelled as byte
tokens, weights are safetensors, candidate ranking has three modes with MDL as the default, and
every circumstance a model is trained on has a public verb. The reference checkpoint is
[`psaegert/flash-ansr-v25.0-T7-3M`](https://huggingface.co/psaegert/flash-ansr-v25.0-T7-3M).
Generation-1 (v23) checkpoints and configs are not served by this line; `pip install "flash-ansr<0.13"`
remains their pairing. Requires `simplipy>=0.14.6,<0.15` and `symbolic-data>=0.18,<0.19`.

### Added
- **One verb per trained circumstance.** `fit` and `infer` are the fitting verbs. `predict_y`
  interpolates a point set (or, with `expression=`, evaluates the given expression at the query
  points), `predict_complexity` asks the model for its own complexity hypothesis under the
  `<hypothesize>` licence and records whether it would have opened the block unprompted,
  `predict_constants` samples the constants of an expression from the model's posterior (the
  `<predict_constants>` infilling block, restricted to the byte alphabet as in training, with
  per-byte log-probabilities and a count of steps whose unrestricted argmax would have left it),
  and `score_outliers` returns raw per-point outlier probabilities from the encoder head. Every
  verb refuses at call time, before the encoder runs, when the checkpoint lacks the block it needs,
  and `v1..vn` variable aliases resolve once at the boundary.
- **`conditioned=` on every decoder verb, and `predict_y(expression=...)`.** `condition_dropout`
  routes a share of training instances to the learned `null_memory`, and the `<predict_y>` block
  is written in two placements, before `<expression>` (data alone) or after it (data and
  expression). `fit`, `infer`, `predict_y`, `predict_constants` and `predict_complexity` take
  `conditioned=` (default `True`); `predict_y` takes `expression=`; `X`/`y` may be `None`
  whenever `conditioned=False`. On a checkpoint without `optional_condition` the knob raises
  `CapabilityUnavailable` rather than silently conditioning. `score_outliers` has no such knob:
  the head reads the encoder directly and has no null path. `fit(conditioned=False)` proposes
  from the prior and fits to the data; the data still selects the winner, it just does not shape
  the proposals.
- **`emission=` on `fit` / `infer` / `predict`**: `'fittable'` (default) has the model spell the
  typed literals and leave every fittable constant as a placeholder for the refiner;
  `'constants'` is the unflagged training format in which the model predicts every constant.
- **`complexity=` conditioning speaks the trained grammar.** The `<complexity> <float>
  </complexity>` block is emitted bare as a prefix element with mu on the numeric channel, exactly
  as training wrote it. `Candidate.mu` reports simplipy's complexity of the skeleton (the unit the
  prompt consumes), computed over the refined survivors and `None` when the engine will not price
  a dialect.
- **`refiner_scope`: which literals the refiner may move.** The model predicts the typed
  literals, `pow` exponents and `rootn` indices, whose value fixes the expression's domain rather
  than its magnitude, and the refiner fits the rest. `Refiner.fit(..., refine_scope=)`,
  `FlashANSR(refiner_scope=)` / `FlashANSR.load(refiner_scope=)` accept `'fittable'` (default:
  every `<constant>` slot plus every spelled literal simplipy's `mask_fittable` policy would
  abstract; typed literals stay verbatim), `'placeholders'` (only the slots; every spelled literal
  is compiled in) and `'all'` (every literal, typed ones included).
  `flash_ansr.refine.refinement_slots` is the one slot definition the refiner and the verbatim
  seeding share, so `p0` stays aligned by construction and seeds every freed spelling (`-2`,
  `2.5`, `3/2`), not only digit-only tokens.
- **`infer(top_k='all')`** predicts every refined candidate on the support and validation sets;
  `CandidateLedger` carries `n_nodes`, `n_constants`, `mdl`, `score`, `pareto_rank`, `rank` and
  `result_index` (copied from the refined rows, never re-derived from beam ids) so a persisted
  ledger can be re-ranked offline and checked against the live rank 0. `Candidate` gains
  `constants_emitted`, the constants as the model predicted them before refinement, next to the
  refined `constants`.
- **Model weights are safetensors.** `model.safetensors` replaces `state_dict.pt` everywhere
  weights are written or read: `FlashANSRModel.save`/`load`, the set encoder, `FlashANSR.load`,
  and the trainer's resume path. Weights are the artifact people download, so they are stored in
  the format the ecosystem reads: a flat tensor map with a JSON header, no pickle, memory-mappable,
  framework-agnostic. Optimiser, scaler, scheduler and `training_state` stay on `torch.save`.
  `flash_ansr convert-weights <dir>...` writes `model.safetensors` beside an existing
  `state_dict.pt`; legacy pickles are no longer read, and the `FileNotFoundError` names the
  command. The converter refuses a state dict carrying non-tensor entries rather than dropping
  them silently.
- **Training tasks around the expression.** All of them are config-gated, absent from the batch
  surface when unconfigured, and pin their priors explicitly:
  - a **noise mixture** streams noisy targets to the encoder, keeps the clean targets for the
    tasks that must not learn the noise, and labels every contaminated support point;
  - a **per-point outlier head** on the set encoder trains against those labels with a BCE
    auxiliary loss (`outlier_loss_weight`, `outlier_pos_weight`), parameter-free when off so
    existing checkpoints load unchanged;
  - the **`<complexity>` block** conditions on or predicts the complexity of the masked target,
    as a full-precision byte span or as a one-token `<float>` summary; under the
    **`<hypothesize>`** flag, inserted by the harness and never supervised, the model opens the
    block itself and everything after the flag carries loss;
  - the **`<predict_y>` block** holds out one accepted support point and has the model spell its
    clean target, placed before the expression (interpolation) or after it (evaluation);
  - the **`<mask_all>` / `<mask_fittable>` flags** select simplipy's masking policy for the emitted
    expression, so a caller chooses per call whether constants are predicted or placeheld for a
    downstream fitter;
  - the **`<predict_constants>` block** carries one byte span per placeholder after the
    expression, positionally bound, so which constants to predict is stated by the expression
    itself; a partial circumstance masks a random subset of slots on a share of unflagged
    instances so infilling stays in-distribution without a flag;
  - the **`<predict_residual>` block** reports how far the observation at a queried point sits off
    the law (`residual_block`, requires a noise mixture): the coordinates are caller-supplied and
    compact, the displacement is predicted and therefore a byte span; the point stays in the
    encoder's support and is drawn from what `<predict_y>` left, so the two never query the same
    one, and the block is dropped on an unconditioned instance rather than moved.
  Commutative prompt elements are permuted per instance so none welds to a position; the
  hypothesis element is pinned last.
- **Training metrics.** Per-task cross-entropy curves, the `ce_split/{train,val}/` family (every
  task crossed with its conditioning circumstance: expression by data conditioning, by complexity
  presence, by mask policy; `predict_y` by placement and by masked context; constants by flagged
  or partial), the `expression/anchor` split shared by every arm, the composite `val_loss`, and
  every model-quality metric on both sides: `train_outlier_auroc` next to `val_outlier_auroc`,
  with AUPRC alongside. Outlier AUROC/AUPRC are logged on an interval (`outlier_metrics_interval`,
  default 50) because they are rank statistics over every micro-batch's scores; the outlier loss
  is logged every step.
- **Model flags.** `pre_encoder_bits` (16, 32 or 64: one `IEEE754PreEncoder` over every width,
  with the encoder input dimension following the format; the named subclasses stay as aliases),
  `head_pre_logits_norm` (a LayerNorm between the head MLP and the logit projection, bounding the
  norm growth of the byte-token logit rows that cross-entropy cannot see), `outlier_head`,
  `encoder_mask_query_norms` (threads the support-set padding mask into the ISAB self-refinement
  blocks' query and residual-stream SetNorms and zeroes sub-layer outputs on padded query rows,
  so a sample's encoding is invariant to padding length) and `sanitize_input_num` (zeroes the
  numeric-token bit encodings at positions without a numeric payload; the previous guard checked
  `isnan` on the bit encodings, which are never NaN, and so never fired). All default to the
  legacy behaviour so existing checkpoints load and run bit-identically.
- **Trainer.** `validate_num_workers` (config key, `-vw` on the CLI,
  `run()` override): the validation pool coexists with the training pool for the whole run, so it
  gets its own worker count instead of doubling the fleet.
- **Streaming worker pools can outlive one `iterate()`.** `iterate(keep_alive=True)` leaves a
  fully drained stream's pool running so the next identical call reuses it; the caller then owns
  the pool and must `shutdown()`. Validation uses it. An abandoned generator still shuts down,
  and a live pool raises rather than silently serving a request built for different settings.
- **Forbidden non-finite token guard on the simplification path.** `float("inf")` /
  `float("-inf")` / `float("nan")` are encodable vocabulary tokens, and SimpliPy folds a
  degenerate sub-expression to one instead of failing, so such skeletons re-entered the candidate
  stream as valid predictions. `flash_ansr.utils.skeleton.simplify_and_mask` now raises
  `NonFiniteExpressionError`, every candidate producer drops the candidate and counts it
  (`flash_ansr.utils.non_finite_drops()` / `reset_non_finite_drops()`), and the training-data
  ingest direction propagates instead, since symbolic-data rejects these before yielding and one
  arriving means a broken producer contract.
- **`tokenizer.yaml` declares its `constants_format`**, and `Tokenizer.from_config` refuses a
  vocabulary built for a different one, naming it. A vocabulary that declares nothing is
  recognised by its alphabet: one that opens `<ieee754>` spans over the retired 16-symbol nibble
  alphabet is refused with a message naming the `compat/v24-nibbles` tag that still serves it.
- **Run configurations** for the third generation under `configs/v25.0-*` (the 3M `v25.0-T7`
  recipe the reference checkpoint was trained with, and its 20M shape `v25.0-T7-20M`), with the
  `v24.0-T13`..`T16` pilot and full-run configurations of the nibble lane kept for provenance.
  The training catalogs hold out every catalog `srbf` evaluates on, 6,660 expressions across 29
  catalogs, not only FastSRB.

### Changed
- **Constants are IEEE-754 binary64, spelled as 8 byte tokens.** A serialized constant is
  `<ieee754>` + 8 tokens from the 256-symbol `<b00>`..`<bff>` alphabet + `</ieee754>`: 10
  tokens, the same span width as the retired hex-nibble format, over a wider alphabet and at
  double precision. The serializer no longer narrows a fitted constant and no longer refuses a
  finite value for exceeding a narrower format's range. Measured on generated data, 46.5% of
  constants are values binary32 could not represent.
- **The numeric width has one name.** Every numeric surface, encoder input, numeric channel,
  constants, takes its dtype from `flash_ansr.utils.numeric.NUMERIC_DTYPE`. A width mismatch is
  refused where it arises instead of surfacing as a silent cast.
- **A number's spelling follows its producer.** What the model predicts is spelled in IEEE-754
  bytes: expression constants, `<predict_y>`'s target, `<predict_constants>`' values. What the
  caller supplies is a compact `<float>` carrying its value on the numeric channel: `<predict_y>`'s
  coordinates, a stated complexity. `<float>` is forbidden at every generation position and never
  appears inside an expression.
- **`<hypothesize>` marks the boundary between what is given and what is generated.** Properties
  before it are stated by the caller, compact, and may not be restated after it; everything after
  it is the model's own and spelled in bytes. At inference the prompt ends at `<hypothesize>` when
  present and at `<expression>` otherwise, so generation always begins at the last prompt token.
  `mu`, `hypothesize` and `mask` compose in `complexity_prefix`. Query/answer blocks are exempt:
  inside them the loss mask decides, so caller-supplied coordinates stay compact wherever the
  block sits.
- **Candidate ranking is one of three modes, and the default is MDL.** `FlashANSR` /
  `FlashANSR.load` take `ranking_mode` (`'mdl'` | `'weighted'` | `'pareto'`) and that mode's
  knobs: `mdl_strength` (decades of FVU per bit; default 1e-2, one decade per 100 bits),
  `ranking_weights` (a dict over `n_nodes`, `n_constants`, `n_constant_placeholders`,
  `n_typed_literals`, `mdl` (per bit), `neg_log_prob`), `ranking_metrics` + `ranking_tie_break`
  (the non-dominated front's axes and its within-front order; the tie-break may name a metric
  outside the set). A knob given with another mode raises instead of lying dormant.
  `ranking_config()` returns the resolved values. `compile_results` takes the same knobs,
  call-scoped, and never writes them back. The `mdl` metric is simplipy's `complexity()` of the
  realized expression (refined constants substituted), priced in the refine worker; a candidate
  that cannot be priced sorts below every priced one while `mdl` is weighted, and a pool with
  nothing priceable raises `RankingError`. **Breaking:** the loose `node_penalty` /
  `constants_penalty` / `likelihood_penalty` / `mdl_penalty` estimator arguments are gone; the
  pre-0.14 ranking is `ranking_mode='weighted', ranking_weights={'n_nodes': 0.05}`.
- **Results format 2.** `save_results` writes the resolved `ranking` record in place of the four
  loose penalties; `load_results` re-orders the restored table under the file's ranking (warning
  when it differs from the estimator's, never adopting it) and refuses a payload without one.
- **`Candidate.complexity` is `Candidate.n_nodes`**; `Candidate` gains `mdl` (milli-bits of the
  realized expression), `pareto_rank` (-1 under a scalar ranking) and `rank` (position in the
  sorted list). `InferenceResult.to_dataframe()` carries them plus `mu`.
- **The default `emission` is `'fittable'`** (was `'constants'`): the application mode, in which
  the model spells the typed literals and leaves every fittable constant as a placeholder that
  the refiner fits from random inits. Pass `emission='constants'` for the unflagged format.
- **The refiner no longer frees `pow` exponents by default.** It used simplipy's deprecated
  digit-only conversion, which turned `pow x1 2` into `pow x1 C_0` and then fitted a real
  exponent from a random init, `nan` on half the axis and the mechanism behind the measured
  pow-family failures (oracle recovery on FastSRB 24% with exponents freed against 77% with the
  literals fixed). Pass `refine_scope='all'` for the old behaviour.
- **Published constants are round-trip exact.** Every returned expression used to round its
  constants to two decimals, so a converged `6.674e-11` printed as the zero function while the
  reported FVU stayed near zero. Substitution is exact by default; `precision=` on
  `get_expression` is a display-only opt-in.
- **The decode boundary keeps what the model emitted.** `np.pi` and `np.e` sit in the tokenizer's
  special-token section and were deleted from every candidate at decode, leaving an arity-short
  token list the validity gate rejected; `Tokenizer.EXPRESSION_SPECIAL_TOKENS` names the specials
  that are expression content and `decode_expression` keeps them. Sampled candidates are
  de-duplicated on the skeleton with its constant values, not the value-erased skeleton, so three
  draws of the same skeleton with different constants are three candidates and the refiner's
  inits. `initial_tokens` without `input_num` defaults to the numeric channel the checkpoint was
  trained with instead of skipping the numeric embedding.
- **The tagged canonicalization runs in the catalog's configured target canon.** The final
  target spelling follows the same `simplify_mode` as the prefix target; a catalog without the
  knob keeps the historical call byte-identically.
- **Streaming workers are spawned, not forked.** A trainer has CUDA initialised in the parent by
  the time it opens a stream, and forking a CUDA process is undefined. The pool uses an explicit
  spawn context; everything a worker needs is passed explicitly and picklably, shared memory is
  attached by name, and the source config is rebuilt into the worker's own `ProblemSource`. A
  script that opens a pool needs an `if __name__ == "__main__":` guard, because the child
  re-imports the main module (the `flash_ansr` console entry point has one). Pool creation costs
  a fresh interpreter per worker (measured at 8 workers, start-up plus first batch goes from
  0.87 s to 7.7 s); steady-state throughput is unchanged, which is what `iterate(keep_alive=True)`
  amortises.
- **The streaming pool no longer serialises through a manager process.** Per-batch metadata
  rode a `SyncManager` list proxy, one global serialization point that capped the pool at about
  300 instances per second regardless of worker count; it now rides the result queue with the
  batch. Each spawned worker runs with one torch thread, as torch's own `DataLoader` workers do,
  instead of inheriting the full intra-op pool and spin-waiting on it.
- **Placeholding is naive and positional.** Masking a constant no longer asks the engine to
  re-derive the expression and compare: each placeheld literal site simply becomes a `<constant>`
  the model predicts, and that site's value is the block's ground truth. A structurally spelled
  rational contributes one slot per literal, so `3 / 2` masks to `<constant> / <constant>` and
  trains as two predictions. The collection-stability check and its `n_collection_restructured`
  counter are gone, along with `mask_selected_sites` and `nonspecial_site_positions`.
- **`batch_size='auto'` sizes against the device that can report its memory.** A device that
  cannot (CPU, and MPS before its budget query) gets the conservative cap instead of the caps
  measured on a 24 GiB card; MPS reports through `torch.mps.recommended_max_memory()`.
- **Requirements.** `simplipy>=0.14.6,<0.15`, `symbolic-data>=0.18,<0.19`, `safetensors`.

### Fixed
- **Seven public-API surfaces that said one thing and did another.** `Refiner.transform` wrote
  fitted values into the wrong slots whenever the expression carried a numeric literal (on
  `['+','*','2','x1','<constant>']` fitted to `7*x1 + 100` it published `2*x1 + 7.0`); it now walks
  the same token list the fit was built from. `pad_input_set` returned a DataFrame unchanged, so
  `infer` on a DataFrame raised a positional-argument error from the compiled lambda; it converts
  and refuses what it cannot. `compile_results` wrote its overrides onto the estimator, so a
  sweep left every later `fit` ranked under the last value swept; it is call-scoped. Pruned-
  candidate rescoring skipped the numeric channel and so scored under a different model than the
  one that generated the candidate. An unencodable candidate vanished silently; it is a counted
  drop. `constrain_ieee754` on an unsupported checkpoint fails at load with the reason instead of
  after a full encoder forward. `generate()`'s documented `memory=` is forwarded.
- **Selection can no longer be won by a fit that did not happen.** A `NaN` restart loss poisoned
  the fit sort (NaN compares false against everything, so a divergent restart was published while
  an exact fit sat two slots down); `fit_sort_key` sinks non-finite losses and `valid_fit`
  describes index 0. A verbatim constant init was treated as terminal on finiteness alone, so a
  converged-but-catastrophic local optimum cancelled the restarts; the fallback is skipped only
  when the verbatim fit is already perfect, and the two fit sets are merged so the better one
  wins. One non-finite `y` collapsed the ranking to alphabetical order while `fit` reported
  success; the variance is taken over the finite rows and the dropped rows are warned about. The
  finiteness gate re-checks after the float cast, which can manufacture `inf`. A failed `fit`
  no longer leaves the previous problem's results in place.
- **Third-generation checkpoints serve through `FlashANSR.fit`.** The model emits the engine's
  tagged canonical dialect, which the decode boundary now normalises to explicit prefix; a
  sequence carrying tagged delimiters that does not parse is an invalid candidate, not an error.
  A constant-free candidate is a completed fit judged by whether its loss is finite; the zero-
  constant early path used to leave `valid_fit` false, so every constant-free candidate was
  silently discarded.
- **An unrealizable candidate is dropped, not fatal.** A candidate naming an operator the loaded
  engine does not define killed the whole problem's refinement batch; it is dropped like any
  invalid fit, surfaced under `converge_error='print'` and re-raised under `'raise'`.
- **Unconditioned instances no longer lose their `<predict_y>` block.** The gate excluded the
  block from every condition-dropout instance; with the expression in scope the suffix placement
  is function evaluation, a well-posed task, so the block is pinned to the suffix on unconditioned
  instances instead of being dropped.
- **Raw batches held past their turn were a use-after-free, and it segfaulted.** The tensors
  `FlashANSRDataset.iterate` yields view the streaming pool's shared-memory ring and are valid
  only until the pool refills that block. The trainer kept two of them by reference for the
  paired constant-span eval and read them after the loop, a hard `SIGSEGV`. The eval takes a
  copy at capture (`_detach_raw_batch`), and `tests/test_data/test_raw_batch_lifetime.py` pins
  the contract.
- **The `expression/anchor` split** excluded complexity, `predict_y` and mask circumstances but
  not `predict_residual`, so prefix-placed residual rows entered a baseline the docstring
  requires be shaped like the base task. **`ce_split`** had no entry for the residual segment:
  `predict_residual` tokens were supervised but never reported.
- **Encoder padding masks are coerced to `bool` (with a warning) at the `SetTransformer` entry.**
  `scaled_dot_product_attention` interprets float masks as additive logit biases, so a float 0/1
  padding mask silently masked nothing.
- **Cross-attention K/V batches are normalised before the attention call.** Cross-attention
  decodes `choices` rows against a single encoder memory, and leaving the batch dimension to
  broadcast inside `scaled_dot_product_attention` is outside its documented contract: correct on
  CPU and CUDA, silently wrong on MPS once `head_dim >= 64`. The static cross-attention path keeps
  its expanded K/V as a stride-0 view instead of materialising a per-row copy of the encoder
  memory in every layer.
- **The per-candidate refine seed no longer leaks into the caller's global RNG.** The worker
  seeds `np.random` per candidate so a fit is reproducible from its expression hash; run
  in-process, that seeding landed on the caller's global state. The state is saved and restored
  around the fit.
- **Gradient accumulation.** `do_optimizer_step=False` now accumulates: `zero_grad`,
  `unscale_` and gradient clipping moved inside the stepping guard. The trainer raises on a
  `batch_size % gradient_accumulation_steps` remainder instead of silently dropping those samples
  from every step.

### Removed
- **Generation-1 (v23) support, entirely: one generation, one code path.**
  `constant_representation` had `'v23'` as its default in the data layer, so a training config
  that omitted the key silently produced v23 data. `'ieee754_mixed'` is the only legal value and
  the default; a tokenizer without the span tokens is refused at dataset construction. The dead
  conditionals that guarded it are gone with it. The v23 model bundles and their register
  (`configs/v23.0-*`, `configs/v23.2-120M`, `configs/VERSIONS.md`) are deleted; `git` keeps them
  for anyone who needs the recipes under a pinned `flash-ansr<0.13`.
  `configs/v24-template/tokenizer.yaml` drops the eight tokens no run of this generation trained
  on (`<prompt>`, `</prompt>`, and the six term-constraint delimiters).
- **Beam search and MCTS.** `SoftmaxSamplingConfig` is the generation configuration;
  `create_generation_config` rejects any other method by name. In-decode span compaction, the
  per-row decode position it required, `tail_zero_bits`, the per-point residual head and
  `predict_residuals()` go with them.
- **The `<prompt>` wrapper lane.** `PromptFeatureExtractor` and its module, the legacy
  `serialize_prompt` half of `prompt_serialization`, the `PromptFeatures` schema and the metadata
  threading through the estimator, pipeline and trainer. Its successor, bare prefix elements the
  harness force-feeds and loss-masks, is what the models are trained on;
  `serialize_prompt_prefix` stays. `allowed_terms` / `include_terms` / `exclude_terms` are gone
  from `fit()`: they were documented as constraining generation, emitted tokens no checkpoint had
  seen, and were enforced nowhere.
- **The `simplify='sympy'` simplification path.** SymPy simplification was an ablation of the
  product simplifier, and production code carries no ablations. `simplify` is a two-state `bool`
  (`True` = SimpliPy, the default; `False` = no simplification) everywhere it is accepted, and a
  config that asks for the removed path fails loudly at `SoftmaxSamplingConfig` /
  `create_generation_config` / `sample_top_kp` and at `FlashANSRDataset.from_config` for a
  catalog requesting the SymPy skeleton path; it never falls back.
- `flash_ansr.results.compile_results_table`: a second scoring/sort implementation with a subtly
  different guard. `FlashANSR._compile_results_pure` is the one sort.
- Reading `state_dict.pt` checkpoints (see `flash_ansr convert-weights`).

Thanks to Kianté Fernandez (@kiante-fernandez) for the cross-attention, gradient-accumulation,
refine-RNG and batch-sizing fixes (#52, #53, #54, #55, #58).

## [0.13.0] - 2026-08-18

Compatibility release for the simplipy 0.13 line, plus the numeric-constants foundations for
the next model generation. All new decoding features default off; existing configs produce
byte-identical behavior.

### Changed
- **simplipy 0.13 lockstep.** Requirements pin `simplipy>=0.13.0,<0.14`; test engine bundles use
  generation-2 simplipy assets; mask handling ported to the simplipy 0.13 API; symbolic-data
  `>=0.14` contract fix.

### Added
- **Per-constant mixed serialization** (`constant_representation` config gate): numeric constants
  can serialize as a `<float>` summary token or an expanded `<ieee754>` hex-nibble span, mixed
  50/50 per constant; universal loss mask for `<float>`-target positions.
- **Constrained decoding** (`constrain_ieee754`, default off): a decode-time grammar mask at the
  sampling, beam, and static logit sites guaranteeing every opened `<ieee754>` span emits exactly
  8 hex nibbles and closes within the length budget.
- **v24.0 target format**. Expanded constants are HEX NIBBLE spans:
  `<ieee754>` + 8 tokens over the 16-symbol `<h0>`..`<hf>` alphabet + `</ieee754>` = **10 tokens**
  (was 34 with the now-retired `<b0>`/`<b1>` bit tokens). Same float32 value semantics, 4x fewer
  autoregressive steps per constant; nibble order is big-endian (most-significant first). A new
  `configs/v24-template/tokenizer.yaml` pins the v24 target vocabulary: simplipy's tagged canonical
  dialect (`<add> </add> <mul> </mul> <sub> <div>`), the generation-2 23-operator set with no
  generation-1 sugar, the constants format, and **no explicit number tokens at all** (the integers
  -10..10 are retired; `np.pi`/`np.e` stay as symbolic constants). v23 configs are untouched and
  v23-era behavior is byte-identical.
- **KV-span compaction**: closed `<ieee754>` spans compact out of the dynamic KV cache with
  verified equivalence to the fresh forward (atol 1e-5), re-encoding the collapsed `<float>`
  position.
- **`condition_dropout` config key** (default 0) for unconditional-prediction training instances.

### Removed
- **v23-era model support.** flash-ansr 0.12.x remains the supported pairing for v23 models
  (`pip install "flash-ansr<0.13"`); this line targets the next model generation. Tests requiring
  a published model are skipped until new checkpoints exist.

## [0.12.1] - 2026-08-17

- Cap `simplipy>=0.10,<0.12`: simplipy 0.12.0 deletes `SimpliPyEngine.mask` (six call sites here), refuses the generation-1 `dev_7-3` engine the v23 models pin, and silently flips the `explicit_constant_placeholders` default -- 0.12.x of flash-ansr only ever worked against simplipy 0.10/0.11.

## [0.12.0] - 2026-07-26

Compatibility release for simplipy 0.10 (the certificate-algebra engine) and symbolic-data 0.13,
plus a fit-boundary correctness fix. Skeleton canonicalization changes with the new engine
semantics, so candidate keys and selection outcomes can shift slightly vs 0.11.0 -- do not pool
0.11-era result pickles with 0.12-era ones.

### Changed
- **simplipy >= 0.10 lockstep.** Masking (numeric literals -> `<constant>`) is a separate,
  terminal `engine.mask()` step since simplipy 0.9 -- all six deployed canonicalization sites now
  call `mask(simplify(...))` explicitly, and the removed `max_pattern_length` keyword is gone
  from every call (rule application is always unrestricted). Requirements pin `simplipy>=0.10`
  and `symbolic-data>=0.13` (older flash-ansr versions break against simplipy >= 0.10: the
  removed keyword raises `TypeError` in the decode path).

### Fixed
- **Refiner scores on the fitted domain (R1).** Candidate scoring masked non-finite rows on `y`
  only; a non-finite `X` row is outside the domain the simplification rules are certified on and
  now excludes the row at the fit boundary as well (no-op on finite data).

## [0.11.0] - 2026-07-10

Research-to-production upstream: corrected candidate scoring (scale-invariant FVU + ranking fix) and the
rewritten Monte-Carlo tree-search decoder (batched + asynchronous overlapped refinement). Softmax sampling
remains the recommended decode method; benchmarked at deployed scale, MCTS matches its recovery but costs
more wall-clock and refiner calls -- it ships as a correct, fully-supported alternative.

### Changed
- **BREAKING (scoring semantics): scale-invariant `compute_fvu`.** The absolute `FLOAT64_EPS` variance
  floor is gone: FVU = `loss / variance` with explicit edge cases (`sample_count <= 1` -> raw loss;
  non-finite loss/variance -> `+inf`; zero variance -> `0.0` iff the residual is exactly zero else
  `+inf`). The old floor spuriously rated ANY candidate near-perfect on tiny-magnitude targets (the
  constant-candidate mis-selection bug). `normalize_variance` is DEPRECATED (retained for imports only).
- **BREAKING (ranking): `score_from_fvu` treats a non-finite or negative FVU as the WORST score
  (`+inf`), not the best.** Previously a diverged/invalid candidate mapped to the floor (best finite
  score) and could out-rank real fits. A genuine perfect fit (`fvu == 0.0`) still gets the best finite
  score via the floor.
- **Selection variance now uses `ddof=0`** (`y.var(unbiased=False)`), matching the evaluation-side FVU
  definition so selection and evaluation agree.
- **MCTS decoder rewritten** (`decoding/mcts.py`, `generation/mcts.py`): value-guided best-first search
  (max-backup PUCT) whose value function is a full constant-refinement per distinct canonical candidate;
  refine-budget-driven stopping; canonical (simplify+constantify) dedup shared with the refiner cache so
  each candidate is refined exactly once (search fits are reused at deploy time). `invalid_penalty`
  default corrected `1e6 -> 1.0` (the old magnitude poisoned mean-backup).
- **MCTS batched + asynchronous execution:** leaf-parallel batched policy/rollout forwards
  (`batch_width`), and an opt-in overlapped event loop (`async_search`, `inflight`, `gpu_batch`) that
  runs GPU generation concurrently with pool refinement via non-blocking futures.

### Added
- `RecoverableForkPool.submit()`: non-blocking single-job submission returning a `Future` (pure
  pass-through; never re-forks -- the async decode path's transport).
- `MCTSGenerationConfig`: `refine_budget`, `max_rollouts`, `batch_width`, `async_search`, `inflight`,
  `gpu_batch`, `backup`, `value_objective`, `fpu_reduction`, `renormalize_prior`,
  `reward_log_fvu_hi/lo`, `rollout_resample_retries` (validated; full `to_kwargs` round-trip).
- High-constant beams: candidate pruning falls back to a bounded deterministic mask set above
  12 constants instead of the exhaustive `2**n` powerset (from 0.10.x-era production hardening).
- Tests: `test_mcts_async.py` (byte-identity of the async loop vs the synchronous search at
  `inflight=1`, budget exactness, virtual-loss accounting, order-invariance); scoring regression tests
  for the scale-invariance + ranking fixes; MCTS config-surface contract tests.

## [0.10.0] - 2026-07-01

Post-release audit round (deferred tiers C + D): fixes the two misspelled public class names, clearer
config errors, and a `convert_data` de-duplication. Re-pinned `symbolic-data>=0.10`.

### Changed
- **BREAKING: fixed two misspelled public names, no alias.** `convert_data.TestSetParaser` ->
  `TestSetParser` and `preprocessing.FlashASNRPreprocessorConfig` -> `FlashANSRPreprocessorConfig`.
  Update imports; there is no deprecated alias.
- **BREAKING (transitive): `symbolic-data>=0.10`.** `LampleChartonCatalog.load` now returns the
  catalog object only; the flash-ansr data path is updated to match.
- **`FlashANSRModel.from_config` validates required keys up front** and raises one clear `KeyError`
  naming the missing key(s) and listing the keys present, instead of an opaque bare `KeyError` from
  deep in the constructor on config drift.

### Fixed
- **`FastSRBParser`: a missing / `None` / empty `prepared` cell is counted as missing and skipped**
  instead of raising `AttributeError` (the `^`->`**` replace previously ran before the None check).

### Internal
- De-duplicated the four `convert_data` test-set parsers (SOOSE / Feynman / Nguyen / FastSRB) onto a
  shared `TestSetParser._process_expression` / `_finalize` pipeline (~130 lines removed).
  **Behavior note:** all four parsers are now **fail-loud on an unparseable expression by default** --
  a malformed input raises and aborts the import (a data problem in a curated set is worth surfacing).
  Pass `parse_data(..., skip_unparseable=True)` for the lenient mode that counts + skips malformed rows
  (e.g. a known-noisy external benchmark file). This unifies the previously-divergent behavior
  (FastSRB used to skip parse errors silently; it now also fails loud by default). Engine-invalid
  (parsed but not representable) and too-many-variable expressions remain the designed, *reported*
  count + skip filters -- they are not errors.

## [0.9.5] - 2026-07-01

### Added
- `Refiner.all_constants_values` public read-only property (the `(constants, covariance, loss)` fit
  attempts, best-first), so downstream consumers (e.g. srbf baselines) no longer reach into the
  private `_all_constants_values`.

### Fixed
- The `convert_data` benchmark parsers guard their percentage prints against an empty test set
  (`/ max(len(test_set_df), 1)`), so converting an empty input no longer raises `ZeroDivisionError`.

## [0.9.4] - 2026-07-01

Post-release audit cleanup + two robustness fixes.

### Fixed
- **`Refiner.fit` accepts a 1-D `y`** `(n,)` (coerced to `(n, 1)`) instead of raising an opaque
  `IndexError`, matching `FlashANSR.fit`.
- **Constant-pruning variant generation is bounded.** Above a threshold of constants the exhaustive
  `2**constant_count` powerset (one tree-prune per mask) is replaced by a deterministic bounded set
  (remove-none/all, each single removal/keep), so a high-constant beam can no longer blow up the
  pruning path (reachable via `prune_constant_budget > 0`). Small expressions are unchanged.
- Clear errors for missing dataset-config keys and for `get_expression()` on an unfitted model;
  `FlashANSRDataset.save()` positional-arg forwarding fixed; `ModelFactory` no longer imports a
  non-existent module; the Feynman parser now counts `n_invalid_expressions` and a stray debug
  `print` was removed; `main(argv)` typed `Sequence[str]`; `to_dataframe` keeps `expression_infix`;
  `FlashANSRPreprocessor.format` guards empty input; docstring fixes.

## [0.9.3] - 2026-07-01

### Fixed
- **`infer()` no longer raises `ConvergenceError` when no beam converges.** It now returns an
  `InferenceResult` with empty `candidates` and the FULL candidate ledger (every generated beam
  classified `FIT_FAILED` / `INVALID`) -- honoring its documented contract exactly when the ledger is
  most useful (total-failure diagnosis). `fit()` still raises on all-fail (its read-back contract is
  unchanged); the behavior is threaded via a new internal `allow_empty` flag on `_compile_results_pure`.

## [0.9.2] - 2026-07-01

Post-release audit fixes (no API change).

### Fixed
- `FlashANSRDataset.compile()` now clones each batch out of the worker pool's shared memory
  (`persistent=True`) before the pool shuts down, fixing a use-after-free: the materialized dataset
  previously held tensors aliasing shared memory that was freed when the generator's `finally`
  triggered shutdown.
- `Refiner._fit` copies `p0` at entry, so per-restart refinement noise is no longer accumulated in
  place across restarts (each restart starts from a fresh copy of the initial guess) and a
  caller-supplied `p0` array is never mutated.

## [0.9.1] - 2026-06-30

Terminology cleanup + the training data layer fully on `symbolic_data` catalogs by name.

### Changed
- **Training data is referenced by catalog name.** Dataset/holdout configs point `source.catalog` /
  `holdout_pools` at the HF catalogs `v23-val` / `fastsrb` (not local saved skeleton-pool dirs);
  `FlashANSRDataset.from_config` resolves a name/path/inline ref via `ProblemSource` (a saved directory
  is still loaded as before). Requires `symbolic-data>=0.9` (declarative-holdout support).
- Purged the term "skeleton pool" from source + docs (`convert_data` runtime warnings/docstrings reworded
  to "catalog"); fixed the `_MOVED_TO_SRBF` redirect (→ `srbf` / `Benchmark` / `LampleChartonModel`) and
  stale module-path comments; documented the `infer()` → `InferenceResult`/`CandidateLedger` API.

### Removed
- Obsolete/broken data-generation scripts (`generate_test_set.sh`, `generate_validation_set.sh`,
  `import_test_sets.sh`) that built the now-superseded saved skeleton-pool dirs.

## [0.9.0] - 2026-06-30

This release completes the data-layer handover to `symbolic_data` and adds a first-class inference
API that returns every candidate (and the fields a benchmark records) directly, so downstream
consumers never scrape model internals.

### Added
- `FlashANSR.infer(X, y, ...) -> InferenceResult`: run symbolic regression on one problem and get the
  results back directly, without `fit()`'s instance-state mutation. An `InferenceResult` carries the
  score-sorted refined `Candidate`s plus a lean, columnar `CandidateLedger` (the FULL generation pool
  joined with the refined survivors, each classified `FIT_OK` / `FIT_FAILED` / `INVALID`). New public
  module `flash_ansr.inference` (`InferenceResult`, `Candidate`, `CandidateLedger`,
  `build_candidate_ledger`, `FIT_OK`/`FIT_FAILED`/`INVALID`).
- Each `Candidate` exposes everything a consumer records per prediction: `raw_beam`, `expression`
  (skeleton tokens), `expression_prefix` (raw substituted prefix), `expression_infix` (the
  variable-mapped infix string, identical to `get_expression(map_variables=True)`), `skeleton_prefix`,
  `constants`, `log_prob`, `score`, `fvu`, `complexity`, `constant_count`, `pruned_variant`, and
  opt-in `y_pred` / `y_pred_val` (computed for the top-k only, default best-only, to avoid OOM at high
  candidate counts).

### Changed (breaking)
- The data/training path now consumes a `symbolic_data.ProblemSource` instead of a `SkeletonPool`.
  `FlashANSRDataset(source=...)`; dataset configs use a `source:` block
  (`source: {catalog: <path|dict>, sampling: {...}}`) in place of the old `skeleton_pool:` key.
  The streaming worker builds a per-worker `ProblemSource` post-fork (each seeded from fresh entropy),
  replacing the previous `os.getpid()`-derived global seeding.
- Pool/catalog config files renamed `skeleton_pool*.yaml` -> `catalog*.yaml` (generative catalogs gain
  a `type: lample_charton` line); the bundled `configs/v23.*` dataset configs are migrated accordingly.
  Saved validation/benchmark pool directories continue to load (a saved catalog directory is read as a
  fixed-skeleton source).
- Preprocessing/conversion parameters renamed off the old term: `FlashANSRPreprocessor(catalog=...)`
  (was `skeleton_pool=`), `convert_data` `base_catalog` (was `base_skeleton_pool`).
- The prompt feature extractor takes an injected `numpy.random.Generator` (no module-global RNG).
- Requires `symbolic-data>=0.7.2`.

### Removed (breaking)
- The top-level `flash_ansr.SkeletonPool` re-export is removed. The procedural generator now lives in
  `symbolic_data` as `LampleChartonCatalog` (a `GenerativeCatalog`); import it from there
  (`from symbolic_data import LampleChartonCatalog`). `flash_ansr.NoValidSampleFoundError` is still
  re-exported from `symbolic_data`.
- The bundled `configs/evaluation/` tree is removed; evaluation/benchmarking lives in the `srbf`
  package, which consumes `FlashANSR.infer()` directly.

## [0.8.0] - 2026-06-29

### Removed (breaking)
- The deprecated `flash_ansr.expressions` shim package (introduced in 0.7.0) is removed. Import the
  expression/data layer from `symbolic_data` instead (installed automatically as a core dependency of
  flash-ansr, or directly).
  The top-level `flash_ansr.SkeletonPool` / `flash_ansr.NoValidSampleFoundError` re-exports are
  unchanged. No `flash_ansr` code imported the shim; it existed only for external back-compat.

## [0.7.0] - 2026-06-28

### Changed (breaking)
- The expression/data layer was carved out into the new `symbolic_data` package; `flash_ansr.expressions.*`
  became deprecation shims (removed in 0.8.0) re-exporting from `symbolic_data`. `symbolic-data` is now a
  runtime dependency. The standalone data CLI (`import-data` / pool create/split) was dropped; model
  commands are unchanged.

## [0.6.1] - 2026-06-27

A small maintenance release.

### Changed
- Default Weights & Biases logging mode for training is now `disabled` (CLI `--mode` and
  `Trainer.train(..., wandb_mode=...)`). Training works out of the box without a W&B account or
  network; pass `--mode online` (or `wandb_mode="online"`) to enable logging.

### Internal
- Moved the `simplify="sympy"` timeout helper to a dependency-light leaf module
  (`flash_ansr.utils.sympy_timeout`); the model and the data/sampling module now import it from there. No
  behaviour change; this decouples the helper from the data/sampling module ahead of a future
  package split.
- The `simplify="sympy"` path now raises a clear, actionable `ImportError` (pointing at
  `pip install flash-ansr[sympy]`) if `sympy` is ever unavailable. In practice `sympy` ships as a
  transitive dependency of `torch`, so this is defensive only.

## [0.6.0] - 2026-06-26

A scope-focused release: the evaluation framework, comparison baselines, and benchmarks are split
out into a standalone companion package, [**srbf**](https://github.com/psaegert/srbf) (Symbolic
Regression Benchmark Framework). `flash-ansr` is now the lean product: load a pretrained model,
`fit(X, y)`, get an expression, or train your own. Use `srbf` for systematic benchmarking and to
evaluate models beyond Flash-ANSR.

### Breaking Changes
- **Evaluation and baselines moved to `srbf`.** Install with `pip install srbf`. The following are no
  longer importable from `flash_ansr` (a helpful redirect error points to srbf):
  - `flash_ansr.Evaluation` -> `from srbf import Benchmark` (the evaluation engine was subsequently
    renamed to the top-level `srbf.Benchmark`)
  - `flash_ansr.SkeletonPoolModel`, `flash_ansr.BruteForceModel` -> `from srbf.baselines import ...`
  - the `flash_ansr.eval`, `flash_ansr.baselines`, and `flash_ansr.benchmarks` modules, and the
    NeSymReS adapter `flash_ansr.compat.nesymres`.
- **CLI:** the `flash_ansr evaluate-run` subcommand moved to `srbf`. All other subcommands stay
  (`train`, `install`, `remove`, `generate-/filter-/split-skeleton-pool`, `import-data`,
  `find-simplifications`, `benchmark`, `wandb-stats`). *(The standalone data CLI, including the
  `generate-`/`filter-`/`split-skeleton-pool` and `import-data` commands, was later removed in 0.7.0;
  the current CLI exposes only `train`, `install`, `remove`, `benchmark`, and `wandb-stats`.)*

### Removed
- Eval-only dependencies `editdistance` and `zss` are no longer required by the core package (they
  move with `srbf`).
- `THIRD_PARTY_LICENSES` (NeSymReS/FastSRB notices) moves to `srbf`; flash-ansr core vendors no
  third-party code.

### Added
- Optional classifier-free guidance for optional-condition models: `guidance_weight` on
  `FlashANSRModel.sample_top_kp` (`uncond + w * (cond - uncond)`). Inert by default
  (`guidance_weight=None`/`1.0` is byte-identical to the standard decode path).
- A public-API contract test (`tests/test_public_api_contract.py`) freezes the surface `srbf`
  consumes, so a contract break cannot merge unnoticed.

### Changed
- The optional `[baselines]` extra (sympy, for the moved baseline adapters) is replaced by a
  `[sympy]` extra that enables only the optional `simplify="sympy"` simplification backend. The
  product default simplifies via `simplipy` and needs no sympy.

## [0.5.0] - 2026-06-24

A performance-focused release: substantial inference-time speedups with quality-neutral defaults,
plus new architecture and refinement options.

### Highlights
- Significant inference-time speedups from KV-cache decoding, static (position-indexed) decoding,
  candidate-budget-adaptive batching, and an optional overlapped evaluation pipeline; all designed
  to be quality-neutral.
- New defaults trade a small amount of compute for better recovery out of the box (larger candidate
  budget, automatic batch sizing); see Changed Defaults to reproduce 0.4.x behavior.

### Breaking Changes
- Renamed the `parsimony` keyword to `length_penalty` across the public API
  (`FlashANSR(...)`, `.load(...)`, `.fit(...)`, `.compile_results(...)`). There is no compatibility
  alias: update `parsimony=` call sites to `length_penalty=`.

### Changed Defaults
*(Upgrading without code changes can produce different predictions/scores than 0.4.5. To reproduce
0.4.x behavior, set the values in parentheses.)*
- KV cache enabled by default during decoding (`use_cache=False`).
- Automatic batch sizing for candidate generation (`batch_size=128`).
- Static decoding auto-enabled where applicable (`static_decode=False`).
- Increased default candidate budget in softmax sampling (previous smaller `choices`).
- Experimental constant pruning available in the inference path (`prune_constant_budget=0`).

### Added
- Exclusive Self-Attention (XSA) architecture option, supported under static decoding (bit-identity verified).
- KV-cache and position-indexed static-decode forward path (bit-exact to the dynamic path).
- `OverlappedEvaluationEngine`: an opt-in, quality-neutral cross-problem pipeline that overlaps
  simplification and refinement, with a persistent pre-CUDA refine/simplify pool.
- Constant-refinement initialization options: `cauchy` and `magspan` `p0_noise` inits.
- B1/B2/B4 ablation switches and accompanying configs/tests.
- Option to compute Fisher and Hessian matrices during data generation.
- `length_penalty`, `constants_penalty`, and `likelihood_penalty` recorded in evaluation metadata.
- Provenance metadata and atomic writes for evaluation results.

### Performance
- KV-cache decoding, c-adaptive batching, parallel post-generation simplification, and the overlapped
  evaluation engine reduce end-to-end inference time, validated to be quality-neutral.

### Fixed
- Beam search: correct EOS handling, prevent score mixing on the active-beam fallback, robust to any
  `max_len`, and accurate completion flags with bulk GPU→CPU transfer.
- Guard the FVU computation against finite-divergent overflow (false perfect-fit over-count).
- Improved out-of-vocabulary handling for sympy-based encoding/inference.
- Apply evaluation settings that were previously not propagated to evaluation runs.
- Constant-pruning log-probability rescoring comparability fix.

### Dependencies
- Require `simplipy>=0.3.0` (Rust rewrite; prefix serialization now groups chained `+` left-associatively).
- Declare previously-implicit runtime dependencies: `huggingface_hub`, `sympy` (and lower-bound floors on
  `torch`, `numpy`, `pandas`, `scikit-learn`, `scipy`).
- Drop unused dependencies from the core install (`absl-py`, `einops`, `schedulefree`); `drawdata` and
  `matplotlib` are now demo-only (installed from within the demo notebook).

[0.5.0]: https://github.com/psaegert/flash-ansr/releases/tag/v0.5.0
