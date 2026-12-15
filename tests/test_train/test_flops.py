"""The 6·N·D compute measure: which trained parameters N counts, and on which positions."""
import torch

from flash_ansr import get_path
from flash_ansr.model.flash_ansr_model import FlashANSRModel
from flash_ansr.train.train import Trainer, flops_parameter_counts
from flash_ansr.utils.config_io import load_config

#: Trained parameters that multiply no activation, so the measure leaves them out: the learned memory an
#: unconditioned example reads in place of the encoder's output.
NOT_MULTIPLYING = {"null_memory"}


def _trained(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def _model() -> FlashANSRModel:
    config = load_config(get_path("configs", "test", "model.yaml"))
    config["tokenizer"] = get_path("configs", "v25.0-T8.3-120M", "tokenizer.yaml")
    config["outlier_head"] = True
    return FlashANSRModel.from_config(config)


def test_the_counts_include_both_heads() -> None:
    model = _model()
    encoder, decoder, numeric = flops_parameter_counts(model)
    assert model.outlier_head is not None
    assert encoder == _trained(model.encoder) + _trained(model.outlier_head)
    assert decoder == _trained(model.decoder) + _trained(model.next_token_head)
    assert numeric == _trained(model.numeric_embedding)
    # the stacks alone (the count before 2026-12-15) leave out the next-token head, which runs at every position
    assert decoder > _trained(model.decoder)


def test_every_trained_weight_is_counted_once() -> None:
    model = _model()
    groups: dict[int, str] = {}
    for name in ("encoder", "outlier_head", "decoder", "next_token_head", "numeric_embedding"):
        for parameter in getattr(model, name).parameters():
            assert id(parameter) not in groups, f"{name} shares a parameter with {groups[id(parameter)]}"
            groups[id(parameter)] = name
    outside = {name for name, p in model.named_parameters() if p.requires_grad and id(p) not in groups}
    assert outside <= NOT_MULTIPLYING, f"trained parameters outside the 6·N·D count: {sorted(outside - NOT_MULTIPLYING)}"
    encoder, decoder, numeric = flops_parameter_counts(model)
    rest = sum(p.numel() for name, p in model.named_parameters() if p.requires_grad and name in outside)
    assert encoder + decoder + numeric + rest == model.n_params


def test_step_compute_counts_each_stack_on_its_own_positions() -> None:
    model = _model()
    trainer = object.__new__(Trainer)
    trainer.encoder_parameters, trainer.decoder_parameters, trainer.numeric_parameters = flops_parameter_counts(model)
    points, positions, batch = 300, 40, 8
    expected = 6 * (trainer.encoder_parameters * points + trainer.decoder_parameters * positions) * batch * 1e-15
    assert trainer._pflops(points, positions, batch) == expected
    with_numeric = 6 * (trainer.encoder_parameters * points
                        + (trainer.decoder_parameters + trainer.numeric_parameters) * positions) * batch * 1e-15
    assert trainer._pflops(points, positions, batch, numeric=True) == with_numeric
    trainer.total_pflops = 0.0
    trainer._update_total_pflops(encoder_tokens=points, decoder_tokens=positions, batch_size=batch, numeric=True)
    assert trainer.total_pflops == with_numeric
