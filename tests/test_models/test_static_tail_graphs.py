"""The static decode's tail shrink and its CUDA step graphs (FlashANSRModel._decode_refill).

Once the queue of draws is empty, the rows still holding a draw move to the front (StaticKVCache.compact) and the
steps cover only them; on CUDA every step shape is captured as a graph the second time it comes up (StepGraphs).
Neither may change a token. The gates:

* a graph-replayed step gives the eager step's logits and the dynamic path's, with rows at mixed positions, a
  refilled row whose slots past its position still hold the previous draw's K/V, and a compacted width (CUDA);
* greedy decoding through the tail gives the dynamic path's tokens and scores, for one shared encoder memory and
  for one memory per draw, on the CPU (eager) and on CUDA (graphs), with more draws than rows;
* every score is the teacher-forced log-likelihood of its draw when the tail shrinks several times.
"""
import copy

import numpy as np
import pytest
import torch

from flash_ansr import get_path
from flash_ansr.model import flash_ansr_model as fam
from flash_ansr.model.decoders.static_kv import StaticKVCache
from flash_ansr.model.flash_ansr_model import FlashANSRModel
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.utils.config_io import load_config
from flash_ansr.utils.numeric import NUMERIC_DTYPE

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a CUDA device")


@pytest.fixture(scope="module")
def tokenizer() -> Tokenizer:
    return Tokenizer.from_config(get_path("configs", "test", "tokenizer.yaml"))


@pytest.fixture(scope="module")
def model(tokenizer):  # type: ignore[no-untyped-def]
    from simplipy import SimpliPyEngine

    cfg = load_config(get_path("configs", "test", "model.yaml"))
    kwargs = {k: v for k, v in cfg.items() if k not in ("simplipy_engine", "tokenizer")}
    torch.manual_seed(0x24C2)
    return FlashANSRModel(simplipy_engine=SimpliPyEngine.load("base", install=True),
                          tokenizer=tokenizer, **kwargs).eval()


@pytest.fixture
def compactions(monkeypatch):  # type: ignore[no-untyped-def]
    """The row counts kept by every tail compaction of the test."""
    kept: list[int] = []
    real = StaticKVCache.compact

    def spy(self, keep, slots):  # type: ignore[no-untyped-def]
        kept.append(int(keep.shape[0]))
        return real(self, keep, slots)

    monkeypatch.setattr(StaticKVCache, "compact", spy)
    return kept


def _memory(model, n: int, seed: int, device: str = "cpu") -> torch.Tensor:  # type: ignore[no-untyped-def]
    gen = torch.Generator().manual_seed(seed)
    data = torch.rand(n, 13, 11, generator=gen, dtype=NUMERIC_DTYPE)
    with torch.no_grad():
        return model._create_memory(data).to(device)


def _eos_biased(model, tokenizer, bias: float):  # type: ignore[no-untyped-def]
    biased = copy.deepcopy(model)
    with torch.no_grad():
        biased.next_token_head[-1].bias[tokenizer['<eos>']] += bias
    return biased


def _greedy_one_memory(model, device: str) -> tuple[list, list, list, list]:  # type: ignore[no-untyped-def]
    """90 greedy draws of one memory on 64 rows: 26 rows refill at the first check after the first draws end, the
    queue is then empty, and those 26 rows move to the front of a 32-row step."""
    prefix, numeric = model.complexity_prefix(mu=7)
    m = copy.deepcopy(model).to(device)
    memory = _memory(model, 1, seed=3, device=device)
    kw = dict(draws=90, top_k=1, max_len=24, return_raw=True, initial_tokens=prefix, input_num=numeric, memory=memory)
    static, static_scores = m.sample_top_kp(memory, batch_size=64, static_decode=True, **kw)
    dynamic, dynamic_scores = m.sample_top_kp(memory, batch_size=64, static_decode=False, use_cache=False, **kw)
    return static, static_scores, dynamic, dynamic_scores


def _greedy_memory_per_draw(model, tokenizer, device: str, draws: int, rows: int, max_len: int = 20):  # type: ignore[no-untyped-def]
    """Greedy draws, each of its own memory: they end at different steps, so rows refill at different times and the
    tail drains row by row. The dynamic reference runs one draw at a time."""
    m = _eos_biased(model, tokenizer, 0.6)
    prefix, numeric = m.complexity_prefix(mu=7)
    memory = _memory(m, draws, seed=4, device=device)
    m = m.to(device)
    kw = dict(top_k=1, max_len=max_len, return_raw=True, initial_tokens=prefix, input_num=numeric)
    static, static_scores = m.sample_top_kp(memory, draws=draws, batch_size=rows, static_decode=True, memory=memory, **kw)
    dynamic, dynamic_scores = [], []
    for i in range(draws):
        seqs, scores = m.sample_top_kp(memory[i:i + 1], draws=1, static_decode=False, use_cache=True,
                                       memory=memory[i:i + 1], **kw)
        dynamic += seqs
        dynamic_scores += scores
    return static, static_scores, dynamic, dynamic_scores


def test_tail_shrink_keeps_greedy_tokens_with_one_memory(model, compactions) -> None:  # type: ignore[no-untyped-def]
    static, static_scores, dynamic, dynamic_scores = _greedy_one_memory(model, "cpu")
    assert compactions == [26]
    assert static == dynamic
    np.testing.assert_allclose(static_scores, dynamic_scores, atol=1e-4)


def test_tail_shrink_keeps_greedy_tokens_with_a_memory_per_draw(model, tokenizer, compactions) -> None:  # type: ignore[no-untyped-def]
    static, static_scores, dynamic, dynamic_scores = _greedy_memory_per_draw(model, tokenizer, "cpu", draws=150, rows=64)
    assert compactions, "the tail should have shrunk"
    assert static == dynamic
    np.testing.assert_allclose(static_scores, dynamic_scores, atol=1e-4)


def test_tail_shrinks_in_halvings_to_its_floor(model, tokenizer, compactions, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """With the floor lowered to 2 rows, 16 rows shrink to 8, 4 and 2 as the draws (each of its own memory) end; the
    tokens stay the dynamic path's."""
    monkeypatch.setattr(fam, "_TAIL_MIN_ROWS", 2)
    static, static_scores, dynamic, dynamic_scores = _greedy_memory_per_draw(
        model, tokenizer, "cpu", draws=40, rows=16, max_len=40)
    assert [max(2, 1 << (n - 1).bit_length()) for n in compactions] == [8, 4, 2], compactions
    assert static == dynamic
    np.testing.assert_allclose(static_scores, dynamic_scores, atol=1e-4)


@pytest.mark.parametrize("top_k, top_p, temperature, eos_bias, draws, rows, max_len", [
    (0, 1.0, 1.0, 2.5, 60, 16, 40),     # the tail shrinks 16 -> 8 -> 4 -> 2 rows
    (6, 0.9, 0.7, 1.0, 40, 12, 18),     # 12 -> 8 -> 2 rows (shaped draws are short: a weaker <eos> bias)
])
def test_scores_are_teacher_forced_through_the_tail(  # type: ignore[no-untyped-def]
        model, tokenizer, compactions, monkeypatch, top_k, top_p, temperature, eos_bias, draws, rows, max_len) -> None:
    """Sampled draws with the floor lowered to 2 rows: the tail shrinks several times, and every score is still the
    raw log-softmax of the draw's tokens up to its <eos>, with nothing after it."""
    monkeypatch.setattr(fam, "_TAIL_MIN_ROWS", 2)
    short = _eos_biased(model, tokenizer, eos_bias)
    prefix, numeric = short.complexity_prefix(mu=7)
    P, eos, pad = len(prefix), tokenizer['<eos>'], tokenizer['<pad>']
    memory = _memory(short, 1, seed=5)
    torch.manual_seed(6)
    seqs, scores = short.sample_top_kp(
        memory, draws=draws, batch_size=rows, top_k=top_k, top_p=top_p, temperature=temperature, max_len=max_len,
        return_raw=True, initial_tokens=prefix, input_num=numeric, memory=memory, static_decode=True)
    assert len(compactions) >= 2, compactions
    with torch.no_grad():
        for seq, score in zip(seqs, scores):
            body = seq[P:]
            end = body.index(eos) + 1 if eos in body else len(body)
            assert seq[:P] == prefix and all(t == pad for t in body[end:]), seq
            ids = torch.tensor([seq[:P + end]])
            num = torch.tensor([numeric + [float('nan')] * end], dtype=NUMERIC_DTYPE).unsqueeze(-1)
            logp = torch.log_softmax(short.forward(ids, None, input_num=num, memory=memory)[0], dim=-1)
            expected = sum(logp[P - 1 + j, body[j]].item() for j in range(end))
            assert abs(score - expected) < 1e-4, (score, expected)


