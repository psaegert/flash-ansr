"""Acceptance test T5 for the v24 constants DECODER pathway: the decoder numeric pathway.

T8/T9 (compaction equivalence) are GONE: under the owner's 2026-08-27 ruling every
model-predicted number stays an `<ieee754>` span everywhere, so no compact view of an
emitted constant exists to be equivalent to.

NOTE on the test engine: the configs/test bundle references the generation-1 'dev_7-3'
simplipy asset, refused at load by the simplipy generation gate this repo now targets (a
pre-existing baseline condition, out of scope here). Models are therefore constructed
directly from the configs/test model kwargs with the generation-2 'base' engine, the
pattern lane C1 established.
"""
import pytest
import torch

from flash_ansr import get_path
from flash_ansr.data.collate import BatchFormatter
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.utils.config_io import load_config

COMPACT_TOKEN = "<float>"

# The repo-standard logits-equivalence tolerance: the dynamic KV-cache tests and the
# static-decode Stage-1 gate both use allclose atol=1e-5 (see tests/test_models/
# test_kv_cache.py and static_kv.py). T8 pins the same bar.
LOGITS_ATOL = 1e-5


@pytest.fixture(scope="module")
def tokenizer() -> Tokenizer:
    return Tokenizer.from_config(get_path("configs", "test", "tokenizer.yaml"))


@pytest.fixture(scope="module")
def engine():  # type: ignore[no-untyped-def]
    from simplipy import SimpliPyEngine

    return SimpliPyEngine.load("base", install=True)


def _tiny_model(tokenizer: Tokenizer, engine, seed: int = 0x24C2):  # type: ignore[no-untyped-def]
    from flash_ansr.model.flash_ansr_model import FlashANSRModel

    cfg = load_config(get_path("configs", "test", "model.yaml"))
    kwargs = {k: v for k, v in cfg.items() if k not in ("simplipy_engine", "tokenizer")}
    torch.manual_seed(seed)
    model = FlashANSRModel(simplipy_engine=engine, tokenizer=tokenizer, **kwargs)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# T5 — numeric pathway: the <float> value embedding actually reaches the decoder
# ---------------------------------------------------------------------------

_T5_ROW = ["<bos>", "<expression>", "x1", "*", "<float>", "+", "x2", "</expression>", "<eos>"]
_T5_FLOAT_POS = _T5_ROW.index("<float>")


def _t5_collated_batch(tokenizer: Tokenizer, value: float, x: torch.Tensor, y: torch.Tensor) -> dict:
    numeric = [float("nan")] * len(_T5_ROW)
    numeric[_T5_FLOAT_POS] = value
    formatter = BatchFormatter(tokenizer=tokenizer)
    batch = {
        "input_ids": [tokenizer.encode(_T5_ROW)],
        "input_num": [numeric],
        "x_tensors": [x.clone()],
        "y_tensors": [y.clone()],
        "constants": [[value]],
    }
    return formatter.collate(batch, device="cpu")


def test_t5_numeric_pathway_reaches_decoder(tokenizer: Tokenizer, engine) -> None:  # type: ignore[no-untyped-def]
    model = _tiny_model(tokenizer, engine)
    torch.manual_seed(0x24C5)
    x, y = torch.randn(6, 10), torch.randn(6, 1)

    batch_a = _t5_collated_batch(tokenizer, 2.5, x, y)
    batch_b = _t5_collated_batch(tokenizer, -1.25, x, y)

    # The two collated batches differ ONLY in the <float> value on the numeric channel
    # (NaN-aware comparison: NaN == NaN counts as "same" on the no-value channel).
    assert torch.equal(batch_a["input_ids"], batch_b["input_ids"])
    num_a = batch_a["input_num"].squeeze(-1)
    num_b = batch_b["input_num"].squeeze(-1)
    differs = (num_a != num_b) & ~(torch.isnan(num_a) & torch.isnan(num_b))
    assert differs.nonzero().tolist() == [[0, _T5_FLOAT_POS]]

    with torch.no_grad():
        data = torch.cat([batch_a["x_tensors"], batch_a["y_tensors"]], dim=-1)
        logits_a = model(batch_a["input_ids"], data, input_num=batch_a["input_num"],
                         data_attn_mask=batch_a["data_attn_mask"])
        logits_b = model(batch_b["input_ids"], data, input_num=batch_b["input_num"],
                         data_attn_mask=batch_b["data_attn_mask"])

    q = _T5_FLOAT_POS
    # Upstream of the <float> position: bit-identical (causality: the value cannot leak back).
    assert torch.equal(logits_a[:, :q], logits_b[:, :q])
    # At and downstream of it: the value embedding must reach the decoder — every position
    # differs (the <float> position itself sees its own numeric embedding).
    per_position_diff = (logits_a[0] - logits_b[0]).abs().amax(dim=-1)
    for p in range(q, len(_T5_ROW)):
        assert per_position_diff[p] > 0.0, f"position {p} logits identical: numeric pathway severed"


def test_t5_ablation_reproduces_token_only_path(tokenizer: Tokenizer, engine) -> None:  # type: ignore[no-untyped-def]
    # Ablation is an EXTERNAL patch on this test's model instance, never a switch in the
    # model class (owner ruling 2026-08-17: production stays clean and minimal; experiments
    # patch it or branch off it). Severing only the decoder's `extra_parallel_embeddings`
    # argument and landing bitwise on token-only logits ALSO proves that argument is the
    # sole route by which `input_num` reaches the logits.
    model = _tiny_model(tokenizer, engine)
    torch.manual_seed(0x24C5)
    x, y = torch.randn(6, 10), torch.randn(6, 1)
    batch = _t5_collated_batch(tokenizer, 2.5, x, y)
    batch_other = _t5_collated_batch(tokenizer, -1.25, x, y)
    data = torch.cat([batch["x_tensors"], batch["y_tensors"]], dim=-1)

    orig_decoder_forward = model.decoder.forward

    def severed_forward(*args, **kwargs):  # type: ignore[no-untyped-def]
        kwargs["extra_parallel_embeddings"] = None
        return orig_decoder_forward(*args, **kwargs)

    with torch.no_grad():
        logits_token_only = model(batch["input_ids"], data, input_num=None,
                                  data_attn_mask=batch["data_attn_mask"])

        model.decoder.forward = severed_forward  # type: ignore[method-assign]
        try:
            logits_ablated = model(batch["input_ids"], data, input_num=batch["input_num"],
                                   data_attn_mask=batch["data_attn_mask"])
            logits_ablated_other = model(batch_other["input_ids"], data, input_num=batch_other["input_num"],
                                         data_attn_mask=batch_other["data_attn_mask"])
        finally:
            del model.decoder.forward  # drop the instance shadow; the class method takes over again
        logits_live = model(batch["input_ids"], data, input_num=batch["input_num"],
                            data_attn_mask=batch["data_attn_mask"])

    # Ablating the pathway reproduces the token-only embedding EXACTLY (bitwise).
    assert torch.equal(logits_ablated, logits_token_only)
    # Under ablation the differing value cannot reach the decoder at all.
    assert torch.equal(logits_ablated, logits_ablated_other)
    # The patch is not sticky: removed, the pathway is live again.
    assert not torch.equal(logits_live, logits_token_only)
