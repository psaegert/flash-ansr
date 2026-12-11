"""The fused QK-norm is an inference-time switch: the same float32 computation as the elementwise chain in one
rms_norm call, taken only with gradients off, so training numerics and checkpoints are unchanged."""
import pytest
import torch

from flash_ansr.model.common.components import QKNorm, set_fused_qk_norm
from flash_ansr.model.decoders.transformer import TransformerDecoder

B, M, VOCAB, DIM, HEADS, LAYERS, FFN, MAX_LEN, INPUT_DIM = 2, 5, 37, 32, 4, 2, 64, 64, 16


def _norm(head_dim: int = 64) -> QKNorm:
    torch.manual_seed(0)
    norm = QKNorm(head_dim)
    with torch.no_grad():
        norm.weight.copy_(torch.rand(head_dim) * 2 + 0.1)   # a trained gain, not the all-ones init
    return norm


def _decoder() -> TransformerDecoder:  # the rehearsal's decoder flags on a tiny model
    torch.manual_seed(0)
    return TransformerDecoder(
        vocab_size=VOCAB, input_dim=INPUT_DIM, model_dim=DIM, n_layers=LAYERS, n_heads=HEADS, max_seq_len=MAX_LEN,
        ffn_hidden_dim=FFN, dropout=0.0, use_rope_self_attn=True, gate_self_attn=True, gate_cross_attn=True,
        qk_norm_self_attn=True, qk_norm_cross_attn=True,
    ).eval()


def test_off_by_default_and_not_in_the_state_dict():
    norm = _norm()
    assert norm.fused is False
    assert set(norm.state_dict()) == {"weight"}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_equals_the_elementwise_chain(dtype):
    norm = _norm()
    torch.manual_seed(1)
    x = (torch.randn(128, 10, 3, 64) * 7.0).to(dtype)
    with torch.no_grad():
        ref = norm(x)
        norm.fused = True
        out = norm(x)
    assert out.dtype == ref.dtype == dtype
    if dtype == torch.float32:
        torch.testing.assert_close(out, ref, rtol=1e-6, atol=1e-6)
    else:   # one rounding to bfloat16 at the end in both: equal, or one bf16 ulp apart where float32 rounding differs
        torch.testing.assert_close(out.float(), ref.float(), rtol=2 ** -7, atol=0.0)


def test_gradients_on_keep_the_elementwise_chain_bit_for_bit():
    norm = _norm()
    x = torch.randn(4, 10, 3, 64, requires_grad=True)
    ref = norm(x)
    set_fused_qk_norm(norm)
    out = norm(x)   # grad mode on: the switch is ignored
    assert torch.equal(out, ref)
    out.sum().backward()
    assert x.grad is not None


def test_the_switch_reaches_every_qk_norm_and_the_decoder_output_is_unchanged():
    dec = _decoder()
    torch.manual_seed(1)
    memory = torch.randn(B, M, INPUT_DIM)
    tokens = torch.randint(0, VOCAB, (B, 9))
    with torch.no_grad():
        ref = dec.forward(tokens, memory)
        assert set_fused_qk_norm(dec) == LAYERS * 2 * 2   # q and k norm in self- and cross-attention per layer
        out = dec.forward(tokens, memory)
        assert set_fused_qk_norm(dec, enabled=False) == LAYERS * 2 * 2
        back = dec.forward(tokens, memory)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    assert torch.equal(back, ref)


def test_models_without_qk_norm_report_zero():
    torch.manual_seed(0)
    dec = TransformerDecoder(vocab_size=VOCAB, input_dim=INPUT_DIM, model_dim=DIM, n_layers=LAYERS, n_heads=HEADS,
                             max_seq_len=MAX_LEN, ffn_hidden_dim=FFN, dropout=0.0)
    assert set_fused_qk_norm(dec) == 0
