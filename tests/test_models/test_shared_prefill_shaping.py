"""The cached dynamic sampler with more draws than ``batch_size``: one prefill serves every mini-batch.

``_shared_prefill`` computes the prefill once and hands each mini-batch a stride-0 view of its logits. The sampler
used to shape those logits in place (top-k mask, temperature divide, top-p mask): the first mini-batch shaped them
for every later one, whose first token was then sampled and scored from shaped logits (top-k), or the in-place write
raised (temperature, top-p). The cached path must give what the uncached path gives, which prefills every row.
"""
import numpy as np
import pytest
import torch

from flash_ansr import get_path
from flash_ansr.model.flash_ansr_model import FlashANSRModel
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.utils.config_io import load_config
from flash_ansr.utils.numeric import NUMERIC_DTYPE


@pytest.fixture(scope="module")
def model() -> FlashANSRModel:
    from simplipy import SimpliPyEngine

    tokenizer = Tokenizer.from_config(get_path("configs", "test", "tokenizer.yaml"))
    cfg = load_config(get_path("configs", "test", "model.yaml"))
    kwargs = {k: v for k, v in cfg.items() if k not in ("simplipy_engine", "tokenizer")}
    torch.manual_seed(0x24C2)
    return FlashANSRModel(simplipy_engine=SimpliPyEngine.load("base", install=True),
                          tokenizer=tokenizer, **kwargs).eval()


@pytest.mark.parametrize("top_k, top_p, temperature", [(1, 1.0, 1.0), (5, 0.8, 0.7), (0, 1.0, 1.5)])
def test_every_mini_batch_samples_from_the_unshaped_prefill(model, top_k, top_p, temperature) -> None:  # type: ignore[no-untyped-def]
    # A prompt without numbers: the shared prefill engages only when every row's numeric channel compares equal.
    prefix = [model.tokenizer['<bos>']]
    data = torch.rand(1, 13, 11, generator=torch.Generator().manual_seed(3), dtype=NUMERIC_DTYPE)
    with torch.no_grad():
        memory = model._create_memory(data)
    kw = dict(draws=5, batch_size=2, top_k=top_k, top_p=top_p, temperature=temperature, max_len=20, return_raw=True,
              initial_tokens=prefix, memory=memory, static_decode=False)
    torch.manual_seed(0)
    cached, cached_scores = model.sample_top_kp(memory, use_cache=True, **kw)
    torch.manual_seed(0)
    uncached, uncached_scores = model.sample_top_kp(memory, use_cache=False, **kw)
    assert cached == uncached
    np.testing.assert_allclose(cached_scores, uncached_scores, atol=1e-4)
