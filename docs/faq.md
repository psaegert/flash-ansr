# FAQ & Troubleshooting

### Where are models downloaded to?

`install_model(MODEL)` downloads to `./models/` in the package root by default, and `FlashANSR.load(directory=get_path('models', MODEL))` reads from there. Set the `FLASH_ANSR_ROOT` environment variable to point `get_path`/`get_root` at a different project root.

### How do I run on GPU vs CPU?

Flash-ANSR follows standard PyTorch device handling. Move the model with `.to(device)` after loading:

```python
import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = FlashANSR.load(...).to(device)
```

If CUDA is unavailable, everything runs on CPU (slower, but functional).

### Constant refinement is using too many CPU cores

Constant refinement runs a parallel worker pool. By default (`workers=None`) the pool uses every core the process may run on: all of the machine's, unless a SLURM allocation or `taskset` gives it fewer. On a shared machine without such a restriction that oversubscribes the CPUs. Cap it explicitly at load time through the compute config:

```python
FlashANSR.load(..., compute={"workers": N, "persistent_pool": True})
```

Pass an explicit integer to cap the pool size (`0` disables multiprocessing). This is the right knob on shared machines where the default would oversubscribe the CPUs.

### Do the workers change the result?

No. A seeded fit gives the same constants, scores and order at any number of workers. The longest candidates are fitted first, and a worker that has no candidate left takes single starting points of the fits that are still running. The starting points are drawn before the first of them is fitted, so it does not matter which process fits one. `compute={"share_starts": False}` lets every worker fit its own starting points only, for example to compare times. Where a system has no file locks (Windows), nothing is shared.

Starts are shared through nameless files in shared memory (`/dev/shm`, else the temporary folder). For each worker, such a file holds the data of the fit it offers and the outcomes that other workers have left for it, until that fit ends. With the methods `least_squares_trf` and `least_squares_dogbox` an outcome contains the Jacobian matrix (points times constants), so with many points and constants the files can be many times as large as the data. For each worker the main process keeps three files open, and two without sharing: with the common limit of 1,024 open files (`ulimit -n`) a pool can have about 330 workers.

### How do I turn off the inference-speed defaults?

KV-cache decoding, auto-batching and static decoding are enabled by default and designed to be quality-neutral. To opt out:

```python
from flash_ansr import SoftmaxSamplingConfig
SoftmaxSamplingConfig(draws=1024, use_cache=False, batch_size=128, static_decode=False)
```

Candidate ranking is configured with `ranking=` on `FlashANSR.load` (`"mdl"`, or a mapping with `mode` `weighted` / `pareto` and that mode's knobs); a fitted result re-orders under any ranking without a refit: `result.rerank("weighted", weights={"n_nodes": 0.05})`.

### How do I evaluate a model and run benchmarks?

The evaluation engine, baseline adapters, benchmarks, and metrics live in the companion package [**srbf**](https://github.com/psaegert/srbf) (Symbolic Regression Benchmark Framework). Install it with `pip install srbf` and see the [srbf repository](https://github.com/psaegert/srbf) for usage. Flash-ANSR itself still provides the `FlashANSR` API (`.load`, `.fit`, `.predict`, `.get_expression`) and training, but systematic evaluation and benchmarking now live in srbf.

### Where do I report bugs or ask questions?

Open an issue at [github.com/psaegert/flash-ansr/issues](https://github.com/psaegert/flash-ansr/issues).
