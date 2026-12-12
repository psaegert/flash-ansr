"""The public generation config: the factory and its retired methods.

Beam search and MCTS were retired, so `SoftmaxSamplingConfig` is the whole surface. The removed
sampling options are refused by name (tests/test_removed_options.py).
"""
import pytest

from flash_ansr.utils.generation import SoftmaxSamplingConfig, create_generation_config


def test_the_factory_serves_softmax_sampling_and_names_the_retired_methods() -> None:
    assert isinstance(create_generation_config(), SoftmaxSamplingConfig)
    assert isinstance(create_generation_config(method='softmax_sampling'), SoftmaxSamplingConfig)
    for retired in ('beam_search', 'mcts'):
        with pytest.raises(ValueError, match='retired'):
            create_generation_config(method=retired)  # type: ignore[arg-type]
