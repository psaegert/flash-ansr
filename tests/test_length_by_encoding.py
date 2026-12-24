"""``overlong: redraw_formula``: the catalog draws another formula exactly for one whose encoded target cannot fit
``max_seq_len``, whatever its stored length, and every such redraw is counted."""
from __future__ import annotations

import os
import pickle
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml
from symbolic_data import ProblemCatalog, ProblemSource
from symbolic_data.generative import LONG_FOR_TEST, LONG_STORED
from test_exact_numbers import _exact_tokenizer_config, exact_tokenizer  # noqa: F401  (fixture)

from flash_ansr import FlashANSRDataset
from flash_ansr.data import streaming
from flash_ansr.data.fixed_set_build import build_fixed_set
from flash_ansr.data.streaming import LENGTH_COUNTER_KEYS, SIMPLIPY_MAX_TOKENS, LengthTest, write_target
from flash_ansr.model.tokenizer import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
REFUSED, OVER_STORED = LENGTH_COUNTER_KEYS
SEED = 7
#: Over the length of some of the test catalog's formulas, under that of others.
SHORT = 14
UNITS = {"p_identity": 0.0, "log2_scale_max": 3, "log2_literal_max": 40, "max_redraws": 8}


def _source_config(max_length: int = 1024, products: bool = False) -> dict[str, Any]:
    """The test catalog with half of its numbers rounded, so that some are written as values; ``products``: products of
    short numbers and two inputs only, whose number a change of units re-values."""
    with open(os.path.join(HERE, "..", "configs", "test", "catalog_train.yaml")) as handle:
        config = yaml.safe_load(handle)
    config["simplipy_engine"] = "base"          # loads in a tenth of a second
    config["sample_strategy"] = {**config["sample_strategy"], "max_length": max_length, "max_tries": 50}
    config["literal_prior"] = {"name": "recorded", "kwargs": {
        "base": {"name": "cauchy", "kwargs": {"loc": 0, "scale": 5}}, "p_full": 0.5, "digits_low": 1,
        "digits_high": 8}}
    if products:
        config["operator_weights"] = {"*": 20, "abs": 1}
        config["variables"] = ["x1", "x2"]
        config["sample_strategy"].update(min_operators=1, max_operators=3)
        config["literal_prior"]["kwargs"].update(p_full=0.0, digits_high=2)
    return {"catalog": config, "sampling": {"n_support": 16}}


def _source(max_length: int = 1024, products: bool = False, seed: int | None = None) -> ProblemSource:
    return ProblemSource(_source_config(max_length, products),
                         rng=None if seed is None else np.random.default_rng(seed))


@pytest.fixture(scope="module")
def source() -> ProblemSource:
    return _source()


def _stream(tokenizer: Tokenizer, max_seq_len: int, max_length: int = 1024, products: bool = False, steps: int = 3,
            **options: Any) -> tuple[list[list[str]], dict[str, int]]:
    """The training sequences of a seeded one-worker stream, and its counters."""
    vocab = list(tokenizer.vocab)
    sequences = []
    with FlashANSRDataset(source=_source(max_length, products), tokenizer=tokenizer, target_dialect="tagged",
                          **options) as dataset:
        for batch in dataset.iterate(steps=steps, batch_size=16, num_workers=1, seed=SEED, max_seq_len=max_seq_len):
            sequences += [[vocab[i] for i in row if vocab[i] != "<pad>"] for row in batch["input_ids"].tolist()]
        return sequences, dict(dataset.stream_counters)


def _fill(dataset: FlashANSRDataset, contents: list[int | None], max_seq_len: int, seed: int | None = None,
          ) -> list[tuple[list[list[int]], dict[str, Any]]]:
    """What the stream's worker writes for jobs with these contents (the seed of a batch, or None in a seeded stream), run
    in this process: per batch the rows of ``input_ids`` without the padding, and the payload."""
    pool, sent = dataset._stream, []
    pool.initialize(prefetch_factor=len(contents), batch_size=16, n_per_equation=1, max_seq_len=max_seq_len,
                    num_workers=1, seed=seed)
    slots = [pool.acquire_slot() for _ in contents]
    jobs = iter(zip(slots, contents))

    def recv() -> tuple[int, int | None]:
        for job in jobs:
            return job
        raise EOFError                                                  # the main process has closed the pipe

    streaming._fill_slots(SimpleNamespace(recv=recv), SimpleNamespace(send_bytes=sent.append), pool._shm_configs,
                          pool._worker_configs[0])
    pad = dataset.tokenizer["<pad>"]
    rows = [[[i for i in row if i != pad] for row in pool.buffers["input_ids"][slot].tolist()] for slot in slots]
    return list(zip(rows, map(pickle.loads, filter(None, sent)), strict=True))      # an empty message asks for a job


def test_the_length_is_the_streams(exact_tokenizer: Tokenizer) -> None:  # noqa: F811
    """The test's length of a formula is the length of the sequence the stream writes for it, start, end, wrappers and
    numbers included. The parent's source with the worker's seed draws the worker's problems."""
    sequences, _ = _stream(exact_tokenizer, 1024)
    source = ProblemSource(_source_config(), rng=np.random.default_rng([SEED, 0]))
    length_test = LengthTest(source.catalog, exact_tokenizer, 1024, units=False)
    problems = (problem for problem in source if not problem.is_placeholder)
    lengths = [length_test.shortest_length(next(problems).skeleton) for _ in sequences]
    assert lengths == [len(sequence) for sequence in sequences]
    assert len(set(lengths)) > 5
    assert any("<frac>" in sequence for sequence in sequences)


def test_a_formula_is_kept_by_its_encoded_length(source: ProblemSource,  # noqa: F811
                                                 exact_tokenizer: Tokenizer) -> None:  # noqa: F811
    """A sum of ten inputs is 19 tokens stored and 16 encoded (<bos> <expression> <add> x1 ... x10 </add>
    </expression> <eos>): a decoder of 16 takes it. ``0.001 x1`` is 3 tokens stored and 12 encoded: one of 11 does
    not."""
    long_sum = ["+"] * 9 + [f"x{i}" for i in range(1, 11)]
    small = ["*", "0.001", "x1"]
    for formula, encoded in ((long_sum, 16), (small, 12)):
        assert LengthTest(source.catalog, exact_tokenizer, encoded, units=False)(formula)
        assert not LengthTest(source.catalog, exact_tokenizer, encoded - 1, units=False)(formula)


def test_a_number_the_units_can_change_counts_as_one_token(source: ProblemSource,  # noqa: F811
                                                           exact_tokenizer: Tokenizer) -> None:  # noqa: F811
    """0.001 becomes <constant> under some change of units, so a formula with it is not refused for its spelling; 250,
    an integer, is never re-valued and counts as written."""
    fixed = LengthTest(source.catalog, exact_tokenizer, 1024, units=False)
    free = LengthTest(source.catalog, exact_tokenizer, 1024, units=True)
    small, integer = ["*", "0.001", "x1"], ["*", "250", "x1"]
    assert fixed.shortest_length(small) - free.shortest_length(small) == 4       # <frac> <1> <10> _0 _0
    assert fixed.shortest_length(integer) == free.shortest_length(integer) == 9


def test_every_sequence_fits_and_every_redraw_is_counted(exact_tokenizer: Tokenizer) -> None:  # noqa: F811
    sequences, counters = _stream(exact_tokenizer, SHORT, overlong="redraw_formula")
    assert len(sequences) == 48
    assert max(map(len, sequences)) <= SHORT
    assert counters[REFUSED] > 0
    assert counters[OVER_STORED] == 0
    # Without a change of units the length test decides as the stream does: nothing is left for the stream's own test.
    assert counters["n_overlong_redrawn"] == 0


def test_formulas_over_the_stored_limit_are_counted(exact_tokenizer: Tokenizer) -> None:  # noqa: F811
    _, counters = _stream(exact_tokenizer, 1024, max_length=8, overlong="redraw_formula")
    assert counters[OVER_STORED] > 0
    assert counters[REFUSED] == 0


def test_the_streams_own_test_catches_what_the_units_lengthen(exact_tokenizer: Tokenizer) -> None:  # noqa: F811
    """Under changes of units a kept formula can still be written too long; the stream redraws that problem whole."""
    # 8 tokens hold a number times an input exactly when the number is <constant> or one token.
    sequences, counters = _stream(exact_tokenizer, 8, products=True, overlong="redraw_formula", units_block=UNITS)
    assert max(map(len, sequences)) == 8
    assert counters[REFUSED] > 0
    assert counters["n_overlong_redrawn"] > 0


@pytest.mark.parametrize("overlong", ["raise", "redraw"])
def test_the_other_modes_test_no_formula(exact_tokenizer: Tokenizer, overlong: str) -> None:  # noqa: F811
    """The new mode changes no draw while every formula fits, and the other modes carry none of its counters."""
    sequences, counters = _stream(exact_tokenizer, 1024, overlong=overlong)
    assert not set(LENGTH_COUNTER_KEYS) & set(counters)
    tested, tested_counters = _stream(exact_tokenizer, 1024, overlong="redraw_formula")
    assert sequences == tested
    assert tested_counters[REFUSED] == tested_counters[OVER_STORED] == 0


def test_the_form_the_test_wrote_is_not_written_again(exact_tokenizer: Tokenizer,  # noqa: F811
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    source = _source(seed=SEED)
    engine = source.catalog.simplipy_engine
    length_test = LengthTest(source.catalog, exact_tokenizer, 1024, units=False)
    source.catalog.length_test = length_test
    problems = iter(source)
    for _ in range(20):
        problem = next(problems)
        if problem.is_placeholder:
            continue
        plain = write_target(engine, problem, length_test.mode)
        with monkeypatch.context() as patch:
            patch.setattr(streaming, "tagged_canonical", None)          # a second canonicalization would raise
            assert write_target(engine, problem, length_test.mode, known=length_test.known) == plain
    other = SimpleNamespace(skeleton=["sin", "x1"], constants=[])       # another formula is canonicalized as ever
    assert write_target(engine, other, length_test.mode, known=length_test.known)[1] == ["sin", "x1"]


def test_the_worker_takes_the_form_the_test_wrote(exact_tokenizer: Tokenizer,  # noqa: F811
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """Each formula the stream's worker draws is canonicalized once, by the length test, and none a second time for its
    target."""
    tested, canonicalized = [], []
    shortest_length, tagged_canonical = LengthTest.shortest_length, streaming.tagged_canonical
    monkeypatch.setattr(LengthTest, "shortest_length", lambda self, expression: (
        tested.append(list(expression)), shortest_length(self, expression))[1])
    monkeypatch.setattr(streaming, "tagged_canonical", lambda engine, expression, mode=None: (
        canonicalized.append(list(expression)), tagged_canonical(engine, expression, mode=mode))[1])
    with FlashANSRDataset(source=_source(), tokenizer=exact_tokenizer, target_dialect="tagged",
                          overlong="redraw_formula") as dataset:
        (_, payload), = _fill(dataset, [None], 1024, seed=SEED)
    assert len(payload["metadata"]) == 16
    assert len(tested) >= 16
    assert canonicalized == tested


def test_every_batch_of_a_stream_without_a_seed_is_tested(exact_tokenizer: Tokenizer) -> None:  # noqa: F811
    """There each batch comes from a new source on the worker's catalog. The catalog keeps the length test, each batch
    counts its own redraws, and a batch is still the first one of the one-worker stream with its seed."""
    def dataset() -> FlashANSRDataset:
        return FlashANSRDataset(source=_source(), tokenizer=exact_tokenizer, target_dialect="tagged",
                                overlong="redraw_formula")
    with dataset() as stream:
        batches = _fill(stream, [1, 2, 3], SHORT)
    for seed, (rows, payload) in zip((1, 2, 3), batches, strict=True):
        assert max(map(len, rows)) <= SHORT
        with dataset() as stream:
            (first, counted), = _fill(stream, [None], SHORT, seed=seed)
        assert rows == first
        assert payload[REFUSED] == counted[REFUSED] > 0


def test_formulas_that_are_not_too_long_are_left_to_the_stream(source: ProblemSource,  # noqa: F811
                                                               exact_tokenizer: Tokenizer) -> None:  # noqa: F811
    """A placeholder's value is not drawn yet, and a non-finite form is no question of length."""
    length_test = LengthTest(source.catalog, exact_tokenizer, 2, units=False)
    assert not length_test(["sin", "x1"])
    assert length_test(["*", "<constant>", "x1"])
    assert length_test(["*", 'float("inf")', "x1"])


def test_a_catalog_that_takes_no_length_test_is_refused(exact_tokenizer: Tokenizer) -> None:  # noqa: F811
    with pytest.raises(ValueError, match="takes a length test"):
        LengthTest(SimpleNamespace(sample_strategy={"max_length": 1}), exact_tokenizer, 1024, units=False)


def test_a_dataset_refuses_such_a_catalog_before_it_streams(exact_tokenizer: Tokenizer) -> None:  # noqa: F811
    source = ProblemSource({"catalog": ProblemCatalog.from_problems([])})
    with FlashANSRDataset(source=source, tokenizer=exact_tokenizer, target_dialect="tagged", overlong="redraw"):
        pass
    with pytest.raises(ValueError, match=r"takes a length test, which this one \(ProblemCatalog\) does not"):
        FlashANSRDataset(source=source, tokenizer=exact_tokenizer, target_dialect="tagged", overlong="redraw_formula")


def test_simplipy_reads_as_many_tokens_as_stated(source: ProblemSource) -> None:  # noqa: F811
    """``SIMPLIPY_MAX_TOKENS`` is a copy of SimpliPy's limit: that many tokens are simplified, one more is refused, in
    both dialects."""
    engine = source.catalog.simplipy_engine
    prefix = ["sin"] + ["+", "x1"] * (SIMPLIPY_MAX_TOKENS // 2 - 1) + ["x1"]
    tagged = ["<add>"] + ["x1"] * (SIMPLIPY_MAX_TOKENS - 2) + ["</add>"]
    assert len(prefix) == len(tagged) == 4096
    assert engine.simplify(prefix) == ["sin", "*", "2048", "x1"]
    assert engine.simplify(tagged) == ["<mul>", "4094", "x1", "</mul>"]
    for longer in (["sin", *prefix], ["<add>", "x1", *tagged[1:]]):
        with pytest.raises(ValueError, match="too long"):
            engine.simplify(longer)


def test_a_formula_simplipy_cannot_read_is_refused(source: ProblemSource,  # noqa: F811
                                                   exact_tokenizer: Tokenizer) -> None:  # noqa: F811
    """The longest formula SimpliPy reads is tested by its encoded length, however long its stored form: 2 x1 + 1023 /
    x1, written term by term, is 4096 tokens in the tagged dialect and short once like terms are collected. A longer
    one, in the tagged dialect or as stored, is refused, not an error."""
    length_test = LengthTest(source.catalog, exact_tokenizer, 1024, units=True)
    longest = ["+", "x1"] * 2 + ["+", "inv", "x1"] * 1022 + ["inv", "x1"]
    assert len(length_test.engine.to_tagged(longest)) == SIMPLIPY_MAX_TOKENS
    assert length_test.shortest_length(longest) < 24
    assert length_test(longest)
    for unreadable in (["+", "x1", *longest], ["+", "x1"] * 2048 + ["x1"]):
        with pytest.raises(ValueError, match="too long"):
            length_test.shortest_length(unreadable)
        assert not length_test(unreadable)


def test_a_fixed_set_holds_no_formula_over_the_length(tmp_path: Any) -> None:
    """The build serves its file through the stream, where a sequence over the length would stop it."""
    recipe = {"source": _source_config(), "tokenizer": _exact_tokenizer_config(), "target_dialect": "tagged",
              "overlong": "redraw_formula"}
    log = build_fixed_set(recipe, str(tmp_path / "val.npz"), size=12, seed=0, max_seq_len=SHORT, batch_size=6,
                          num_workers=1)
    assert log["formulas_redrawn_for_length"][LONG_FOR_TEST] > 0
    assert LONG_STORED not in log["formulas_redrawn_for_length"]
    assert log["drops"]["by_reason"].get("longer_than_max_seq_len", 0) == 0      # no units: the test's length is final


def test_a_fixed_set_drops_what_its_units_write_too_long(tmp_path: Any) -> None:
    """The build draws an entry's units as the stream will: what it keeps, the stream can serve (its check would fail
    otherwise), a formula that fits only in those units included, and what they write over the length is dropped by
    name."""
    recipe = {"source": _source_config(products=True), "tokenizer": _exact_tokenizer_config(),
              "target_dialect": "tagged", "overlong": "redraw_formula", "units_block": UNITS}
    # 8 tokens hold a number times an input exactly when the number is <constant> or one token.
    log = build_fixed_set(recipe, str(tmp_path / "val.npz"), size=30, seed=0, max_seq_len=8, batch_size=6,
                          num_workers=1)
    dropped = [entry for entry in log["drops"]["entries"] if entry["reason"] == "longer_than_max_seq_len"]
    assert len(dropped) == log["drops"]["by_reason"]["longer_than_max_seq_len"] > 0
    assert all(int(entry["detail"].removesuffix(" tokens")) > 8 and entry["skeleton"] for entry in dropped)
    assert log["n_drawn"] == 30 + len(log["drops"]["entries"])
    source = _source(products=True)
    as_drawn = LengthTest(source.catalog, Tokenizer.from_config(_exact_tokenizer_config()), 8, units=False)
    kept = ProblemCatalog.from_npz(str(tmp_path / "val.npz")).problems
    assert any(as_drawn.shortest_length(problem.skeleton) > 8 for problem in kept)
