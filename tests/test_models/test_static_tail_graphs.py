"""The static decode's tail shrink and its CUDA step graphs (FlashANSRModel._decode_refill).

Once the queue of draws is empty, the rows still holding a draw move to the front (StaticKVCache.compact) and the
steps cover only them; on CUDA every step shape is captured as a graph the second time it comes up (StepGraphs).
Neither may change a token. The gates:

* a graph-replayed step gives the eager step's logits and the dynamic path's, with rows at mixed positions, a
  refilled row whose slots past its position still hold the previous draw's K/V, and a compacted width (CUDA);
* greedy decoding through the tail gives the dynamic path's tokens and scores, for one shared encoder memory and
  for one memory per draw, on the CPU (eager) and on CUDA (graphs), with more draws than rows;
* every score is the teacher-forced log-likelihood of its draw when the tail shrinks several times;
* under bf16 autocast and the same seed, the decode with graphs gives the very draws of the decode without (CUDA).
"""
import copy

import numpy as np
import pytest
import torch

from flash_ansr import get_path
from flash_ansr.model import flash_ansr_model as fam
from flash_ansr.model.decoders.static_kv import StaticKVCache, StepGraphs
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


@pytest.fixture
def graphs(monkeypatch):  # type: ignore[no-untyped-def]
    """Every StepGraphs object a decode creates."""
    made: list[StepGraphs] = []

    class Recording(StepGraphs):
        def __init__(self, step):  # type: ignore[no-untyped-def]
            super().__init__(step)
            made.append(self)

    monkeypatch.setattr(fam, "StepGraphs", Recording)
    return made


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


@CUDA
def test_graph_step_matches_the_eager_step_and_the_dynamic_path(model, tokenizer) -> None:  # type: ignore[no-untyped-def]
    """Gate a. Two caches step the same rows, one through StepGraphs (captured at a shape's second step, replayed
    after), one eagerly. Row 0 takes a shorter draft at step 9 (its slots past the new position hold the first
    draft's K/V); at step 13 only rows 0 and 2 hold a draft and move to the front of a 2-row step. The slots read are
    the furthest position rounded up to 16, so the shapes repeat and a graph recorded for fewer slots must not serve
    a step that needs more."""
    dev = torch.device("cuda")
    gpu = copy.deepcopy(model).to(dev)
    prefix, numeric = gpu.complexity_prefix(mu=7)
    P, pad = len(prefix), tokenizer['<pad>']
    memory = _memory(model, 1, seed=1, device="cuda")
    gen = torch.Generator().manual_seed(2)
    drafts = [torch.randint(30, len(tokenizer), (n,), generator=gen).tolist() for n in (9, 4, 20, 6, 12)]
    schedule = [(0, 0, 0), (3, 0, 9), (1, 1, 2), (2, 2, 0), (4, 3, 1)]   # (draft, row, start step)
    max_len, rows, compact_at = 48, 4, 13
    num = torch.tensor([numeric], dtype=NUMERIC_DTYPE, device=dev).unsqueeze(-1)
    with torch.no_grad():
        _, past = gpu.forward(torch.tensor([prefix], device=dev), None, memory=memory, use_cache=True, input_num=num)
        attn = gpu.decoder.layers[0].self_attention
        caches = {}
        for mode in ("graph", "eager"):
            caches[mode] = StaticKVCache(n_layers=len(gpu.decoder.layers), batch=rows, n_heads=attn.n_heads,
                                         head_dim=attn.head_dim, max_len=max_len, device=dev, dtype=past[0][0][0].dtype)
            caches[mode].seed_rows(torch.arange(rows, device=dev), past)
        tokens = torch.full((rows, 1), pad, device=dev)
        positions = torch.full((rows,), P, device=dev)
        outs = {mode: torch.zeros(rows, len(tokenizer), device=dev) for mode in caches}

        def stepper(mode):  # type: ignore[no-untyped-def]
            def step(width: int, live: int) -> None:
                logits = gpu.forward_static(tokens[:width], None, memory, caches[mode], positions[:width], live)
                outs[mode][:width].copy_(logits[:, -1])
            return step

        graph_step, eager_step = StepGraphs(stepper("graph")), stepper("eager")
        row_of = {d: r for d, r, _ in schedule}
        width, compared, shapes = rows, 0, set()
        for step in range(20):
            held = {d: step - s for d, _, s in schedule if 0 <= step - s < len(drafts[d])}   # draft -> index
            if step == compact_at:
                keep = sorted(row_of[d] for d in held)
                assert len(keep) == 2
                for cache in caches.values():
                    cache.compact(torch.tensor(keep, device=dev), slots=P + step)
                row_of = {d: keep.index(row_of[d]) for d in held}
                width = 2
            tok = [pad] * width
            pos = [P] * width
            for d, k in held.items():
                tok[row_of[d]], pos[row_of[d]] = drafts[d][k], P + k
            tokens[:width, 0] = torch.tensor(tok)
            positions[:width] = torch.tensor(pos)
            live = 16 * -(-(max(pos) + 1) // 16)
            shapes.add((width, live))
            graph_step(width, live)
            eager_step(width, live)
            for d, k in held.items():
                r = row_of[d]
                ids = torch.tensor([prefix + drafts[d][:k + 1]], device=dev)
                tf_num = torch.tensor([numeric + [float('nan')] * (k + 1)], dtype=NUMERIC_DTYPE, device=dev).unsqueeze(-1)
                ref = gpu.forward(ids, None, input_num=tf_num, memory=memory)[0, -1]
                assert (outs["graph"][r] - outs["eager"][r]).abs().max().item() < 1e-5, f"step {step} draft {d}"
                err = (outs["graph"][r] - ref).abs().max().item()
                assert err < 1e-5, f"step {step} draft {d}: max |dlogit| {err:.2e}"
                compared += 1
    assert compared == sum(len(d) for d in drafts)
    assert shapes == {(4, 16), (4, 32), (2, 32)} and graph_step.captured == 3


@CUDA
def test_greedy_with_step_graphs_matches_the_dynamic_path(model, tokenizer, compactions, graphs) -> None:  # type: ignore[no-untyped-def]
    """Gate b on CUDA, fp32: the decode runs its steps as graphs and shrinks its tail, for one shared memory and one
    memory per draw; the tokens and scores are the dynamic path's."""
    static, static_scores, dynamic, dynamic_scores = _greedy_one_memory(model, "cuda")
    assert compactions == [26] and graphs and all(g.captured for g in graphs)
    assert static == dynamic
    np.testing.assert_allclose(static_scores, dynamic_scores, atol=1e-4)
    compactions.clear()
    graphs.clear()
    static, static_scores, dynamic, dynamic_scores = _greedy_memory_per_draw(model, tokenizer, "cuda", draws=150, rows=64)
    assert compactions and graphs and all(g.captured for g in graphs)
    assert static == dynamic
    np.testing.assert_allclose(static_scores, dynamic_scores, atol=1e-4)


@CUDA
@pytest.mark.parametrize("top_k, temperature", [(0, 1.0), (8, 0.8)])
def test_step_graphs_reproduce_the_eager_draws_in_bf16(model, tokenizer, graphs, monkeypatch,  # type: ignore[no-untyped-def]
                                                       top_k, temperature) -> None:
    """Under bf16 autocast, as deployed, and the same seed, the decode with step graphs gives the very draws and
    scores of the same decode with every step eager: a replay draws its noise from the default generator, advanced
    as the eager step advances it, and runs the eager step's kernels on the autocast cache's weights."""
    m = _eos_biased(model, tokenizer, 1.0)
    prefix, numeric = m.complexity_prefix(mu=7)
    memory = _memory(m, 1, seed=5, device="cuda")
    m = m.to("cuda")
    results = []
    for step_graphs in (fam.StepGraphs, lambda step: step):
        monkeypatch.setattr(fam, "StepGraphs", step_graphs)
        torch.manual_seed(11)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            results.append(m.sample_top_kp(
                memory, draws=300, batch_size=128, top_k=top_k, temperature=temperature, max_len=40, return_raw=True,
                initial_tokens=prefix, input_num=numeric, memory=memory, static_decode=True))
    assert len(graphs) == 1 and graphs[0].captured >= 2
    (graph_seqs, graph_scores), (eager_seqs, eager_scores) = results
    assert graph_seqs == eager_seqs
    assert graph_scores == eager_scores
