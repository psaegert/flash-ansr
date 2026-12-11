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


# --- the explicit inference option: compute.fused_qk_norm on the estimator ---------------------------------------

def _estimator(qk_norm: bool, compute: dict, model=None):  # type: ignore[no-untyped-def]
    from simplipy import SimpliPyEngine

    from flash_ansr import FlashANSR, SoftmaxSamplingConfig, get_path
    from flash_ansr.model.flash_ansr_model import FlashANSRModel
    from flash_ansr.model.tokenizer import Tokenizer
    from flash_ansr.utils.config_io import load_config

    engine = SimpliPyEngine.load("base", install=True)   # not the test config's engine: any SimpliPy version serves it
    tokenizer = Tokenizer.from_config(get_path("configs", "test", "tokenizer.yaml"))
    if model is None:
        cfg = load_config(get_path("configs", "test", "model.yaml"))
        kwargs = {k: v for k, v in cfg.items() if k not in ("simplipy_engine", "tokenizer")}
        kwargs["decoder_attn_qk_norm"] = qk_norm
        kwargs["encoder_attn_qk_norm"] = qk_norm
        torch.manual_seed(0)
        model = FlashANSRModel(simplipy_engine=engine, tokenizer=tokenizer, **kwargs).eval()
    return FlashANSR(simplipy_engine=engine, flash_ansr_model=model, tokenizer=tokenizer,
                     generation_config=SoftmaxSamplingConfig(draws=4, emission='constants'),
                     refine={'n_restarts': 1}, compute=compute, model_directory=None)


def _flags(est):  # type: ignore[no-untyped-def]
    return [m.fused for m in est.flash_ansr_model.modules() if isinstance(m, QKNorm)]


def test_the_option_is_off_by_default_and_strictly_boolean():
    from flash_ansr.estimator_config import ComputeConfig

    assert ComputeConfig().fused_qk_norm is False
    assert ComputeConfig.from_mapping({'fused_qk_norm': True}).as_dict()['fused_qk_norm'] is True
    with pytest.raises(TypeError, match="fused_qk_norm"):
        ComputeConfig(fused_qk_norm='false')   # a truthy string must not switch it on


def test_the_estimator_applies_the_declared_setting_and_reports_it():
    est = _estimator(qk_norm=True, compute={'workers': 0})
    assert _flags(est) and not any(_flags(est)) and est.fused_qk_norm is False

    est = _estimator(qk_norm=True, compute={'workers': 0, 'fused_qk_norm': True})
    assert all(_flags(est)) and est.fused_qk_norm is True
    est.to('cpu')   # moving the model keeps the switch: a plain attribute on the same modules
    assert est.fused_qk_norm is True


def test_a_model_switched_by_hand_is_reset_to_the_declared_setting():
    est = _estimator(qk_norm=True, compute={'workers': 0})
    set_fused_qk_norm(est.flash_ansr_model)
    assert est.fused_qk_norm is True   # the property reads the modules as they stand
    again = _estimator(qk_norm=True, compute={'workers': 0}, model=est.flash_ansr_model)
    assert again.fused_qk_norm is False and not any(_flags(again))


def test_a_partly_fused_model_is_refused_when_read():
    est = _estimator(qk_norm=True, compute={'workers': 0})
    next(m for m in est.flash_ansr_model.modules() if isinstance(m, QKNorm)).fused = True
    with pytest.raises(RuntimeError, match="partly fused"):
        _ = est.fused_qk_norm


def test_a_model_without_qk_norm_reports_none_and_refuses_the_request():
    assert _estimator(qk_norm=False, compute={'workers': 0}).fused_qk_norm is None
    with pytest.raises(ValueError, match="no QK-norm layers"):
        _estimator(qk_norm=False, compute={'workers': 0, 'fused_qk_norm': True})
