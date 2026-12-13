# Evaluation

In flash-ansr 0.6, evaluation, comparison baselines, and systematic benchmarking moved out of this repository into the standalone companion package **srbf** (Symbolic Regression Benchmark Framework).

## Get srbf

```sh
pip install srbf
```

Repository: [https://github.com/psaegert/srbf](https://github.com/psaegert/srbf). See srbf's README for usage (running evaluations, configuring baselines, and external-model setup).

## Evaluation configs

flash-ansr no longer ships evaluation configs. The `configs/` tree holds the training bundles of the current recipe (`v25.0-T8.3-XS`, `-S`, `-M` and `-L`: one recipe at four sizes) and the test suite's `test/` configs; the bundles of earlier releases are in the repository at their release tags (e.g. [v0.19.1](https://github.com/psaegert/flash-ansr/tree/v0.19.1/configs)). Evaluation configs and benchmark assets live in the srbf package, which drives them via `FlashANSR.fit()`.

## What stays in flash-ansr

- Model loading plus `fit` / `predict` via the `FlashANSR` API, see [Getting Started](getting_started.md).
- The `flash_ansr benchmark` CLI for dataset iteration timing.
