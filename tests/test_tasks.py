"""The helpers behind ``score_outliers``: token resolution and the encoder-input packing."""
import numpy as np
import pytest

from flash_ansr.preprocessing import CapabilityUnavailable
from flash_ansr.tasks import _encoder_batch, _require


class _Tok:
    def __init__(self, names):
        self._m = {n: i for i, n in enumerate(names)}

    def __contains__(self, k):
        return k in self._m

    def __getitem__(self, k):
        return self._m[k]


class TestRequire:
    def test_missing_token_refuses_before_compute(self) -> None:
        with pytest.raises(CapabilityUnavailable, match="score_outliers"):
            _require(_Tok(["<bos>"]), "<eos>", "score_outliers")

    def test_present_token_resolves_to_its_id(self) -> None:
        assert _require(_Tok(["<bos>", "<eos>"]), "<eos>", "verb") == 1


class TestEncoderBatch:
    def test_packs_x_and_y_into_one_batch(self) -> None:
        data, mask = _encoder_batch(np.zeros((16, 2), dtype=np.float32), np.ones(16), 3, "cpu")
        assert data.shape == (1, 16, 4)      # padded to n_variables + the y column
        assert mask.shape == (1, 16)
        assert bool(mask.all())

    def test_one_dimensional_x_is_promoted(self) -> None:
        data, _ = _encoder_batch(np.zeros(8, dtype=np.float32), np.ones(8), 1, "cpu")
        assert data.shape == (1, 8, 2)

    def test_length_mismatch_is_refused(self) -> None:
        with pytest.raises(ValueError, match="agree on the number of points"):
            _encoder_batch(np.zeros((16, 1)), np.ones(8), 1, "cpu")

    def test_non_finite_target_is_refused(self) -> None:
        y = np.ones(8)
        y[3] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            _encoder_batch(np.zeros((8, 1)), y, 1, "cpu")


class TestCandidateCarriesBothConstantSets:
    def test_emitted_and_refined_are_separate_fields(self) -> None:
        # constants_emitted is what the MODEL said; constants is what the optimizer made of it.
        # Measured on FastSRB: refinement improves FVU on only 55% of comparable rows, so keeping
        # only the refined values discards a competitive answer on nearly half of them.
        from flash_ansr.inference import Candidate
        c = Candidate(
            raw_beam=[1, 2], expression=['+', '<constant>', 'x1'], slots=[1], expression_prefix=['+', '2.0', 'x1'],
            expression_infix='2.0 + x1', skeleton_prefix=['+', '<constant>', 'x1'],
            constants=[2.5], constants_emitted=[2.0], log_prob=-1.0, score=-3.0, fvu=1e-15,
            n_nodes=3, mu=146000.0, mdl=141000.0, constant_count=1, pruned_variant=False,
            pareto_rank=-1, rank=0)
        assert c.constants == [2.5]
        assert c.constants_emitted == [2.0]

    def test_beams_without_spans_carry_no_emitted_constants(self) -> None:
        from flash_ansr.inference import Candidate
        c = Candidate(
            raw_beam=[1], expression=['x1'], slots=[], expression_prefix=['x1'], expression_infix='x1',
            skeleton_prefix=['x1'], constants=[], constants_emitted=None, log_prob=-1.0,
            score=-1.0, fvu=0.5, n_nodes=1, mu=None, mdl=None, constant_count=0, pruned_variant=False,
            pareto_rank=-1, rank=0)
        assert c.constants_emitted is None
