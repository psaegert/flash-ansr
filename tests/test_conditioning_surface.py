"""The unconditioned (prior) mode is a sampling policy, not a per-call knob."""
import inspect

from flash_ansr.flash_ansr import FlashANSR


def test_fit_reaches_the_unconditioned_mode_through_the_sampling_config() -> None:
    # 0.17: the prior-decode control is a sampling POLICY (guidance_weight=0.0), not a per-call knob.
    from flash_ansr import SoftmaxSamplingConfig
    assert "conditioned" not in inspect.signature(FlashANSR.fit).parameters
    assert SoftmaxSamplingConfig(guidance_weight=0.0).guidance_weight == 0.0
