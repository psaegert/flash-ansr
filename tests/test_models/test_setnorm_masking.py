"""Tests for the mask-aware query-stream set norms, the input_num NaN guard, and the encoder
padding-mask dtype coercion."""
import pytest
import torch

from flash_ansr.utils.numeric import NUMERIC_DTYPE

from flash_ansr import FlashANSRModel, get_path
from flash_ansr.utils.config_io import load_config
from flash_ansr.model.encoders.set_transformer import MAB, SetTransformer
from flash_ansr.model.pre_encoder import IEEE75432PreEncoder


def _make_set_transformer(seed: int = 7) -> SetTransformer:
    torch.manual_seed(seed)
    return SetTransformer(
        input_dim=24, output_dim=None, model_dim=32, n_heads=4, n_isab=2, n_sab=1,
        n_inducing_points=8, n_seeds=4, ffn_hidden_dim=64, dropout=0.0,
    ).eval()


def _encode(model: SetTransformer, x_valid: torch.Tensor, total_len: int) -> torch.Tensor:
    n = x_valid.shape[1]
    x = torch.zeros(1, total_len, x_valid.shape[-1])
    x[:, :n] = x_valid
    mask = torch.zeros(1, total_len, dtype=torch.bool)
    mask[:, :n] = True
    with torch.no_grad():
        return model(x, attn_mask=mask)


class TestQueryMasks:
    def test_the_encoding_does_not_depend_on_padding(self):
        model = _make_set_transformer()
        x_valid = torch.randn(1, 5, 24, generator=torch.Generator().manual_seed(1))
        tight = _encode(model, x_valid, 5)
        padded = _encode(model, x_valid, 64)
        rel = (tight - padded).abs().max() / tight.abs().max()
        assert rel < 1e-4, f"the encoding must not depend on padding length (rel diff {rel:.2e})"

    def test_mab_padded_query_rows_stay_zero(self):
        torch.manual_seed(3)
        mab = MAB(dim_q=16, dim_kv=16, dim=16, n_heads=2, ffn_hidden_dim=32, dropout=0.0).eval()
        query = torch.randn(2, 10, 16)
        query_mask = torch.zeros(2, 10, dtype=torch.bool)
        query_mask[:, :4] = True
        query = query * query_mask.unsqueeze(-1)
        kv = torch.randn(2, 6, 16)
        with torch.no_grad():
            out = mab(query, kv, query_mask=query_mask)
        # Padded rows enter as zero and every sub-layer output is re-masked, so the residual
        # stream stays exactly zero on padding.
        assert torch.equal(out[~query_mask], torch.zeros_like(out[~query_mask]))


class TestMaskDtypeCoercion:
    def test_float_mask_warns_and_matches_bool(self):
        model = _make_set_transformer()
        x_valid = torch.randn(1, 5, 24, generator=torch.Generator().manual_seed(2))
        out_bool = _encode(model, x_valid, 16)
        x = torch.zeros(1, 16, 24)
        x[:, :5] = x_valid
        float_mask = torch.zeros(1, 16)
        float_mask[:, :5] = 1.0
        with pytest.warns(UserWarning, match="non-bool attn_mask"):
            with torch.no_grad():
                out_float = model(x, attn_mask=float_mask)
        # A float 0/1 mask would silently become an ADDITIVE attention bias in SDPA
        # (masking nothing); after coercion it must behave exactly like the bool mask.
        assert torch.equal(out_bool, out_float)


class TestSanitizeInputNum:
    def test_bits_of_nan_are_finite(self):
        # The premise of the fix: the legacy guard checked isnan on the bit encodings,
        # which are ±1 for ANY input (including NaN), so it could never fire.
        bits = IEEE75432PreEncoder(1)(torch.tensor([[[float("nan")]]]))
        assert not torch.isnan(bits).any()
        assert bits.abs().eq(1).all()

    def test_a_token_without_a_number_gets_no_numeric_embedding(self):
        model = FlashANSRModel.from_config(get_path("configs", "test", "model.yaml"))
        model.eval()

        x = torch.rand(2, 10, 11, dtype=NUMERIC_DTYPE)
        input_tokens = torch.randint(
            low=len(model.tokenizer.special_tokens), high=len(model.tokenizer), size=(2, 7)
        )
        input_num = torch.full((2, 7, 1), float("nan"), dtype=NUMERIC_DTYPE)
        input_num[0, 2, 0] = 1.5

        with torch.no_grad():
            without_channel = model(input_tokens, x)
            all_nan = model(input_tokens, x, input_num=torch.full_like(input_num, float("nan")))
            one_number = model(input_tokens, x, input_num=input_num)

        # Only NaN: the numeric channel adds exactly nothing (the embedding's bias included).
        assert torch.equal(without_channel, all_nan)
        # One number: it reaches the decoder.
        assert not torch.equal(all_nan, one_number)


def test_the_test_config_encodes_a_set_independently_of_its_padding() -> None:
    """The encoder memory of an n-point set zero-padded to 1,024 rows behind a row mask, as every training batch
    pads it, equals that of the same set unpadded, as inference passes it."""
    config = load_config(get_path("configs", "test", "model.yaml"))
    config["tokenizer"] = get_path("configs", "v25.0-T8.3-120M", "tokenizer.yaml")
    model = FlashANSRModel.from_config(config).eval()
    n, rows, d = 16, 1024, model.encoder_max_n_variables
    x = torch.randn(1, n, d, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    padded = torch.zeros(1, rows, d, dtype=torch.float64)
    padded[:, :n] = x
    mask = torch.zeros(1, rows, dtype=torch.bool)
    mask[:, :n] = True
    with torch.no_grad():
        tight = model._create_memory(x)
        wide = model._create_memory(padded, mask)
    assert float((tight - wide).norm() / tight.norm()) < 1e-6
