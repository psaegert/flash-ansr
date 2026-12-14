"""The row-refill static decode (FlashANSRModel._sample_top_kp_static).

A fixed set of rows works through a queue of draws, each row at its own position; a row whose draw ends takes the
next draw. The gates:

* one decode step with rows at mixed positions (including a refilled row, whose slots past its new position still
  hold the previous draw's K/V) gives the dynamic path's logits;
* greedy decoding gives the dynamic path's tokens, with more draws than rows (so rows refill), for one shared
  encoder memory and for one memory per draw;
* the score of every draw is the teacher-forced log-likelihood of its tokens, and nothing follows an <eos>;
* the sampled distribution (first token, length) equals the dynamic path's, and the same comparison rejects a
  different temperature.
"""
import numpy as np
import pytest
import torch
from scipy.stats import chi2_contingency

from flash_ansr import get_path
from flash_ansr.model import flash_ansr_model as fam
from flash_ansr.model.decoders.static_kv import StaticKVCache
from flash_ansr.model.flash_ansr_model import FlashANSRModel
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.utils.config_io import load_config
from flash_ansr.utils.numeric import NUMERIC_DTYPE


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


@pytest.fixture(scope="module")
def short_model(model, tokenizer):  # type: ignore[no-untyped-def]
    """The test model with <eos> made likely, so draws end at different, short lengths."""
    import copy
    short = copy.deepcopy(model)
    with torch.no_grad():
        short.next_token_head[-1].bias[tokenizer['<eos>']] += 2.5
    return short


def _memory(model, n: int, seed: int) -> torch.Tensor:  # type: ignore[no-untyped-def]
    gen = torch.Generator().manual_seed(seed)
    data = torch.rand(n, 13, 11, generator=gen, dtype=NUMERIC_DTYPE)
    with torch.no_grad():
        return model._create_memory(data)


def _prefix(model) -> tuple[list[int], list[float]]:  # type: ignore[no-untyped-def]
    return model.complexity_prefix(mu=7)   # <bos> <complexity> <float> </complexity> <expression>, a number at 2


def _teacher_forced_logits(model, memory, prefix, numeric, tokens) -> torch.Tensor:  # type: ignore[no-untyped-def]
    """The dynamic path's next-token logits after `prefix + tokens`, recomputed from scratch."""
    ids = torch.tensor([prefix + tokens])
    num = torch.tensor([numeric + [float('nan')] * len(tokens)], dtype=NUMERIC_DTYPE).unsqueeze(-1)
    return model.forward(ids, None, input_num=num, memory=memory)[0, -1]


def test_step_logits_match_the_dynamic_path_at_mixed_positions(model, tokenizer) -> None:  # type: ignore[no-untyped-def]
    prefix, numeric = _prefix(model)
    P = len(prefix)
    memory = _memory(model, 1, seed=1)
    gen = torch.Generator().manual_seed(2)
    drafts = [torch.randint(30, len(tokenizer), (n,), generator=gen).tolist() for n in (9, 4, 13, 6, 11)]
    # (row, draft, start step): row 0 refills at step 9 with a shorter draft than its first, so its slots past the
    # new position still hold draft 0's K/V; row 1 starts late and refills; row 3 never holds a draft.
    schedule = [(0, 0, 0), (0, 3, 9), (1, 1, 3), (1, 4, 7), (2, 2, 0)]
    max_len = 40
    rows = 4
    with torch.no_grad():
        prefill_logits, past = model.forward(
            torch.tensor([prefix]), None, memory=memory, use_cache=True,
            input_num=torch.tensor([numeric], dtype=NUMERIC_DTYPE).unsqueeze(-1))
        ref = _teacher_forced_logits(model, memory, prefix, numeric, [])
        assert torch.allclose(prefill_logits[0, -1], ref, atol=1e-5)

        attn = model.decoder.layers[0].self_attention
        cache = StaticKVCache(n_layers=len(model.decoder.layers), batch=rows, n_heads=attn.n_heads, head_dim=attn.head_dim,
                              max_len=max_len, device=memory.device, dtype=past[0][0][0].dtype)
        cache.seed_rows(torch.arange(rows), past)
        compared = 0
        for step in range(18):
            tokens = torch.full((rows,), tokenizer['<pad>'])
            positions = torch.full((rows,), P)
            held: dict[int, list[int]] = {}
            for row, d, start in schedule:
                k = step - start
                if 0 <= k < len(drafts[d]):
                    tokens[row] = drafts[d][k]
                    positions[row] = P + k
                    held[row] = drafts[d][:k + 1]
            # the tightest live slice on even steps, the whole buffer on odd ones
            live = int(positions.max()) + 1 if step % 2 == 0 else max_len
            logits = model.forward_static(tokens.unsqueeze(1), None, memory, cache, positions, live)[:, -1]
            for row, seen in held.items():
                ref = _teacher_forced_logits(model, memory, prefix, numeric, seen)
                err = (logits[row] - ref).abs().max().item()
                assert err < 1e-5, f"step {step} row {row}: max |dlogit| {err:.2e}"
                compared += 1
    assert compared == sum(len(d) for d in drafts)


def test_greedy_matches_the_dynamic_path_with_one_memory(model, tokenizer) -> None:  # type: ignore[no-untyped-def]
    prefix, numeric = _prefix(model)
    memory = _memory(model, 1, seed=3)
    before = fam.STATIC_DECODE_CALL_COUNT
    kw = dict(draws=7, top_k=1, max_len=24, return_raw=True, initial_tokens=prefix, input_num=numeric, memory=memory)
    static, static_scores = model.sample_top_kp(memory, batch_size=3, static_decode=True, **kw)
    # use_cache=False: the cached dynamic path scores the first token of every mini-batch after the first from
    # logits an earlier mini-batch already masked in place (they share one stride-0 prefill)
    dynamic, dynamic_scores = model.sample_top_kp(memory, batch_size=3, static_decode=False, use_cache=False, **kw)
    assert fam.STATIC_DECODE_CALL_COUNT == before + 1
    assert static == dynamic
    np.testing.assert_allclose(static_scores, dynamic_scores, atol=1e-4)


def test_greedy_matches_the_dynamic_path_with_a_memory_per_draw(model, tokenizer) -> None:  # type: ignore[no-untyped-def]
    """Every draw reads its own memory, so greedy draws differ and end at different steps: rows refill at
    different times."""
    import copy
    short_model = copy.deepcopy(model)
    with torch.no_grad():   # <eos> the greedy choice for some memories at some steps (lengths 1, 2, 4 and max_len)
        short_model.next_token_head[-1].bias[tokenizer['<eos>']] += 0.6
    prefix, numeric = _prefix(short_model)
    draws, max_len = 11, 20
    memory = _memory(short_model, draws, seed=4)
    kw = dict(top_k=1, max_len=max_len, return_raw=True, initial_tokens=prefix, input_num=numeric)
    static, static_scores = short_model.sample_top_kp(
        memory, draws=draws, batch_size=4, static_decode=True, memory=memory, **kw)
    for i in range(draws):
        dynamic, dynamic_scores = short_model.sample_top_kp(
            memory[i:i + 1], draws=1, static_decode=False, use_cache=True, memory=memory[i:i + 1], **kw)
        assert static[i] == dynamic[0], f"draw {i}"
        assert abs(static_scores[i] - dynamic_scores[0]) < 1e-4
    lengths = {row.index(tokenizer['<eos>']) if tokenizer['<eos>'] in row else max_len for row in static}
    assert len(lengths) >= 3, f"the draws should end at different steps, got lengths {sorted(lengths)}"


@pytest.mark.parametrize("top_k, top_p, temperature", [(0, 1.0, 1.0), (6, 0.9, 0.7)])
def test_scores_are_the_teacher_forced_log_likelihood(short_model, tokenizer, top_k, top_p, temperature) -> None:  # type: ignore[no-untyped-def]
    """The score of a draw is the raw log-softmax of its tokens (before any shaping), summed up to and including
    its <eos>; a row whose draw has ended writes nothing more, even between host checks."""
    prefix, numeric = _prefix(short_model)
    P, max_len, eos, pad = len(prefix), 18, tokenizer['<eos>'], tokenizer['<pad>']
    memory = _memory(short_model, 1, seed=5)
    torch.manual_seed(6)
    seqs, scores = short_model.sample_top_kp(
        memory, draws=25, batch_size=6, top_k=top_k, top_p=top_p, temperature=temperature, max_len=max_len,
        return_raw=True, initial_tokens=prefix, input_num=numeric, memory=memory, static_decode=True)
    ended_early = 0
    with torch.no_grad():
        for seq, score in zip(seqs, scores):
            assert seq[:P] == prefix
            body = seq[P:]
            end = body.index(eos) + 1 if eos in body else len(body)
            ended_early += end < len(body)
            assert all(t == pad for t in body[end:]), seq
            ids = torch.tensor([seq[:P + end]])
            num = torch.tensor([numeric + [float('nan')] * end], dtype=NUMERIC_DTYPE).unsqueeze(-1)
            logp = torch.log_softmax(short_model.forward(ids, None, input_num=num, memory=memory)[0], dim=-1)
            expected = sum(logp[P - 1 + j, body[j]].item() for j in range(end))
            assert abs(score - expected) < 1e-4, (score, expected)
    assert ended_early >= 10, "most draws should end before max_len"


def _first_tokens_and_lengths(model, memory, prefix, numeric, *, static, temperature, draws, seed):  # type: ignore[no-untyped-def]
    eos = model.tokenizer['<eos>']
    torch.manual_seed(seed)
    seqs, _ = model.sample_top_kp(
        memory, draws=draws, batch_size=256, max_len=16, temperature=temperature, return_raw=True,
        initial_tokens=prefix, input_num=numeric, memory=memory, static_decode=static, use_cache=True)
    P = len(prefix)
    first = [s[P] for s in seqs]
    lengths = [s[P:].index(eos) + 1 if eos in s[P:] else 16 - P + 1 for s in seqs]
    return first, lengths


def _chi2_p(a: list[int], b: list[int], min_expected: float = 5.0) -> float:
    """Two-sample chi-square test of homogeneity; categories with fewer than `min_expected` pooled expected
    counts per sample are merged into one."""
    cats = sorted(set(a) | set(b))
    table = np.array([[a.count(c) for c in cats], [b.count(c) for c in cats]], dtype=float)
    keep = table.sum(axis=0) / 2 >= min_expected
    table = np.concatenate([table[:, keep], table[:, ~keep].sum(axis=1, keepdims=True)], axis=1)
    table = table[:, table.sum(axis=0) > 0]
    return float(chi2_contingency(table)[1])


def test_sampled_distribution_matches_the_dynamic_path(short_model) -> None:  # type: ignore[no-untyped-def]
    prefix, numeric = _prefix(short_model)
    memory = _memory(short_model, 1, seed=7)
    draws = 3000
    s_first, s_len = _first_tokens_and_lengths(short_model, memory, prefix, numeric, static=True, temperature=1.0,
                                               draws=draws, seed=8)
    d_first, d_len = _first_tokens_and_lengths(short_model, memory, prefix, numeric, static=False, temperature=1.0,
                                               draws=draws, seed=9)
    assert _chi2_p(s_first, d_first) > 0.01
    assert _chi2_p(s_len, d_len) > 0.01

    # the same comparison can fail: temperature 1.5 against 1.0
    h_first, h_len = _first_tokens_and_lengths(short_model, memory, prefix, numeric, static=True, temperature=1.5,
                                               draws=draws, seed=10)
    assert _chi2_p(h_first, d_first) < 1e-4
    assert _chi2_p(h_len, d_len) < 1e-4


def test_a_prefix_that_ends_or_fills_the_sequence_samples_nothing(model, tokenizer) -> None:  # type: ignore[no-untyped-def]
    memory = _memory(model, 1, seed=11)
    ends = [tokenizer['<bos>'], tokenizer['<eos>']]
    seqs, scores = model.sample_top_kp(memory, draws=3, batch_size=2, max_len=6, return_raw=True,
                                       initial_tokens=ends, memory=memory, static_decode=True)
    assert seqs == [ends + [tokenizer['<pad>']] * 4] * 3 and scores == [0.0] * 3
    full = [tokenizer['<bos>']] + [40] * 5
    seqs, scores = model.sample_top_kp(memory, draws=2, batch_size=2, max_len=6, return_raw=True,
                                       initial_tokens=full, memory=memory, static_decode=True)
    assert seqs == [full] * 2 and scores == [0.0] * 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the VRAM guard reads CUDA memory")
def test_vram_guard_projects_the_cache_of_this_call(model, tokenizer, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """The pre-flight projects max_len slots in the K/V's dtype per row: it refuses a row count whose cache does
    not fit, and passes the same rows at a shorter max_len."""
    import copy
    gpu = copy.deepcopy(model).to('cuda')
    memory = _memory(model, 1, seed=12).to('cuda')
    prefix = [tokenizer['<bos>']]
    layers, heads, head_dim = len(gpu.decoder.layers), 4, 32
    per_slot = 2 * layers * heads * head_dim * 4 * fam._GUARD_OVERHEAD   # fp32 K/V
    rows = 64
    budget = rows * per_slot * 64 / fam._VRAM_GUARD_FRACTION   # fits 64 slots per row, not 128
    real = torch.cuda.mem_get_info

    def scaled(device=None):  # type: ignore[no-untyped-def]
        # the guard's budget = free + (reserved - allocated); make it `budget`
        held = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        return int(budget - held), real(device)[1]

    monkeypatch.setattr(torch.cuda, "mem_get_info", scaled)
    kw = dict(draws=rows, batch_size=rows, return_raw=True, initial_tokens=prefix, memory=memory, static_decode=True)
    with pytest.raises(RuntimeError, match="projected"):
        gpu.sample_top_kp(memory, max_len=128, **kw)
    seqs, _ = gpu.sample_top_kp(memory, max_len=48, **kw)
    assert len(seqs) == rows


def test_generate_hands_the_static_decode_every_draw_at_once(model, tokenizer, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """FlashANSR.generate used to cut the draws into chunks of batch_size and decode each chunk separately; the
    static decode refills its rows from one queue, so it must get every draw in one call."""
    import numpy as np
    from simplipy import SimpliPyEngine
    from flash_ansr import FlashANSR, SoftmaxSamplingConfig

    calls: list[tuple[int, int]] = []
    real = FlashANSRModel._sample_top_kp_static

    def spy(self, data, draws=10, *args, batch_size=128, **kwargs):  # type: ignore[no-untyped-def]
        calls.append((draws, batch_size))
        return real(self, data, draws, *args, batch_size=batch_size, **kwargs)

    monkeypatch.setattr(FlashANSRModel, "_sample_top_kp_static", spy)
    nsr = FlashANSR(simplipy_engine=SimpliPyEngine.load("base", install=True), flash_ansr_model=model,
                    tokenizer=tokenizer, refine={'n_restarts': 1}, compute={'workers': 0}, model_directory=None,
                    generation_config=SoftmaxSamplingConfig(draws=12, batch_size=4, max_len=16, static_decode=True))
    rng = np.random.default_rng(0)
    X = rng.uniform(-3, 3, size=(24, 2))
    nsr.generate(X, X[:, 0] + X[:, 1])
    assert calls == [(12, 4)]
