"""Optimizers for training: the factory, and AdaMuon.

AdaMuon (Si, Zhang, Shen 2025, arXiv:2507.11005) is Muon with an element-wise second moment on the
orthogonalized update and an RMS-aligned rescaling, so the AdamW learning-rate schedule is reused
unchanged. Which parameters it optimizes follows one rule (``ROLE_RULE``): a parameter's optimizer
follows how its input enters. Every dense linear map goes to AdaMuon; lookup tables, the output heads'
final projections and the input-independent parameters stay on AdamW. Both live in ONE
``torch.optim.Optimizer`` here so the trainer's scheduler, checkpoints and resume see a single object.
"""
from __future__ import annotations

import math
from typing import Any, Iterable

import torch
import torch_optimizer
from torch import Tensor, nn

# Quintic Newton-Schulz coefficients (Jordan et al. 2024, the Muon iteration): fast convergence of
# the singular values into a band around 1 rather than exact orthogonality.
_NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)

# The RMS every AdaMuon update is rescaled to, the paper's Adam-matching constant.
_RMS_TARGET = 0.2

#: The rule every parameter role follows. ``parameter_roles`` derives the roles from it by module type, so a
#: layer added later gets its role from what it is, not from a list someone has to remember to update.
ROLE_RULE = (
    "A parameter's optimizer follows how its input enters: every dense linear map (an nn.Linear weight) is a "
    "hidden matrix and uses AdaMuon, except the output heads' final projections; lookup tables (nn.Embedding, "
    "one-hot input), those output projections and the input-independent parameters (biases, norm gains, learned "
    "constant tensors) use AdamW.")

ROLE_HIDDEN_MATRIX = "hidden_matrix"          # a dense linear map: AdaMuon
ROLE_EMBEDDING = "embedding"                  # a lookup table (one-hot input): AdamW, decayed
ROLE_CONSTANT = "constant"                    # a learned input-independent tensor (inducing points, seeds): AdamW, decayed
ROLE_OUTPUT_PROJECTION = "output_projection"  # an output head's final projection: AdamW, decayed
ROLE_VECTOR = "vector"                        # a bias or norm gain: AdamW, not decayed
PARAMETER_ROLES = (ROLE_HIDDEN_MATRIX, ROLE_EMBEDDING, ROLE_CONSTANT, ROLE_OUTPUT_PROJECTION, ROLE_VECTOR)

#: ``input_projections`` values. "adamuon" is the rule. "adamw" reproduces models trained before the rule, which
#: kept the dense layers that read the model's raw numeric input (the model's ``input_projections()``) on AdamW
#: as if they were lookup tables. Fed an always-active bit vector, such a layer turns AdamW's sign-like steps into
#: one shift shared by every input, which can erase what the representation says about the data.
INPUT_PROJECTIONS_RULE = "adamuon"
INPUT_PROJECTIONS_LEGACY = "adamw"
INPUT_PROJECTIONS = (INPUT_PROJECTIONS_RULE, INPUT_PROJECTIONS_LEGACY)


def newton_schulz_orthogonalize_batched(matrices: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
    """Approximately orthogonalize a stack of same-shaped 2-D matrices ``[B, m, n]`` with the quintic
    Newton-Schulz iteration, each one exactly as :func:`newton_schulz_orthogonalize` would: in
    bfloat16, on the smaller side, normalized by its own Frobenius norm. One batched matmul per
    iteration instead of one launch per matrix -- the optimizer step's cost is launches, not FLOPs.
    """
    if matrices.ndim != 3:
        raise ValueError(f"newton_schulz_orthogonalize_batched expects [B, m, n], got shape {tuple(matrices.shape)}")
    x = matrices.to(torch.bfloat16)
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
    a, b, c = _NS_COEFFICIENTS
    for _ in range(steps):
        gram = x @ x.mT
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return x.mT if transposed else x


def newton_schulz_orthogonalize(matrix: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
    """Approximately orthogonalize a 2-D matrix with the quintic Newton-Schulz iteration.

    Runs in bfloat16 on the smaller side of the matrix, exactly as the Muon/AdaMuon reference
    code does; returns a bfloat16 tensor of the input's shape whose singular values sit in a
    band around 1 (the iteration trades exactness for speed).
    """
    if matrix.ndim != 2:
        raise ValueError(f"newton_schulz_orthogonalize expects a 2-D matrix, got shape {tuple(matrix.shape)}")
    return newton_schulz_orthogonalize_batched(matrix.unsqueeze(0), steps=steps, eps=eps).squeeze(0)


def _declared_linear_weights(model: nn.Module, method: str) -> set[int]:
    """``id`` of the weight of every module ``model.<method>()`` returns; each must be an ``nn.Linear``."""
    declared = getattr(model, method, None)
    if not callable(declared):
        return set()
    ids: set[int] = set()
    for module in declared():
        if not isinstance(module, nn.Linear):
            raise ValueError(f"{type(model).__name__}.{method}() must return nn.Linear modules, got {type(module).__name__}")
        ids.add(id(module.weight))
    return ids


def parameter_roles(model: nn.Module, *, input_projections: str) -> dict[str, str]:
    """Role of every trainable parameter of ``model``, derived from ``ROLE_RULE`` by module type.

    ``nn.Linear`` weights are dense linear maps (``hidden_matrix``); ``nn.Embedding`` weights are lookup tables
    (``embedding``); every other parameter is input-independent: biases and norm gains (one-dimensional, or
    broadcast-shaped with one non-unit axis) are ``vector``, larger learned tensors such as inducing points, seed
    vectors and a null memory are ``constant``. The rule's one exception is declared by the model:
    ``output_projections()`` returns the output heads' final ``nn.Linear`` layers (``output_projection``).

    A two-dimensional parameter outside ``nn.Linear`` and ``nn.Embedding`` is refused rather than guessed: custom
    code could apply it as a dense map or read it as a table, and the rule needs to know which.

    ``input_projections="adamw"`` reproduces the grouping of models trained before the rule: the layers the
    model's ``input_projections()`` returns are then ``embedding`` (see ``INPUT_PROJECTIONS``). It has no default
    here, so every caller states the grouping it means; ``build_optimizer`` holds the config default.
    """
    if input_projections not in INPUT_PROJECTIONS:
        raise ValueError(f"input_projections must be one of {INPUT_PROJECTIONS}, got {input_projections!r}")
    outputs = _declared_linear_weights(model, "output_projections")
    legacy = _declared_linear_weights(model, "input_projections") if input_projections == INPUT_PROJECTIONS_LEGACY else set()
    linear = {id(m.weight) for m in model.modules() if isinstance(m, nn.Linear)}
    lookup = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    roles: dict[str, str] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        key = id(p)
        if key in outputs:
            roles[name] = ROLE_OUTPUT_PROJECTION
        elif key in legacy or key in lookup:
            roles[name] = ROLE_EMBEDDING
        elif key in linear:
            roles[name] = ROLE_HIDDEN_MATRIX
        elif p.ndim == 1 or p.numel() == p.shape[-1]:
            roles[name] = ROLE_VECTOR
        elif p.ndim >= 3:
            roles[name] = ROLE_CONSTANT
        else:
            raise ValueError(
                f"parameter_roles: {name} (shape {tuple(p.shape)}) is a 2-D parameter outside nn.Linear and "
                f"nn.Embedding; make it one of those so its role follows from what it is")
    return roles


def _grouped_parameter_names(model: nn.Module, *, weight_decay: float, adam_weight_decay: float,
                             input_projections: str) -> list[tuple[dict[str, Any], list[str]]]:
    """The AdaMuon groups as ``(options, parameter names)``, in the order the optimizer holds them."""
    roles = parameter_roles(model, input_projections=input_projections)
    params = dict(model.named_parameters())
    matrices = [n for n, r in roles.items() if r == ROLE_HIDDEN_MATRIX]
    for n in matrices:
        if params[n].ndim != 2:
            raise ValueError(f"AdaMuon hidden matrices must be 2-D, got {n} with shape {tuple(params[n].shape)}")
    decayed = [n for n, r in roles.items() if r in (ROLE_EMBEDDING, ROLE_CONSTANT, ROLE_OUTPUT_PROJECTION)]
    vectors = [n for n, r in roles.items() if r == ROLE_VECTOR]
    grouped: list[tuple[dict[str, Any], list[str]]] = []
    if matrices:
        grouped.append(({"use_muon": True, "weight_decay": weight_decay, "role": "hidden_matrix"}, matrices))
    if decayed:
        grouped.append(({"use_muon": False, "weight_decay": adam_weight_decay, "role": "embedding_and_output"}, decayed))
    if vectors:
        grouped.append(({"use_muon": False, "weight_decay": 0.0, "role": "vector"}, vectors))
    return grouped


def adamuon_param_groups(model: nn.Module, *, weight_decay: float, adam_weight_decay: float,
                         input_projections: str) -> list[dict[str, Any]]:
    """The three AdaMuon parameter groups, every trainable parameter in exactly one of them.

    hidden matrices -> AdaMuon with ``weight_decay``; lookup tables, learned constants and output projections ->
    AdamW with ``adam_weight_decay``; vectors (biases, norm gains) -> AdamW without decay, the reference
    implementation's split.
    """
    params = dict(model.named_parameters())
    return [{**options, "params": [params[n] for n in names]}
            for options, names in _grouped_parameter_names(model, weight_decay=weight_decay,
                                                           adam_weight_decay=adam_weight_decay,
                                                           input_projections=input_projections)]


def regroup_adamuon_state(state_dict: dict[str, Any], model: nn.Module, *, saved_input_projections: str,
                          input_projections: str, weight_decay: float, adam_weight_decay: float) -> dict[str, Any]:
    """Carry an AdaMuon ``state_dict`` saved under one ``input_projections`` grouping over to another.

    Every parameter that stays on the same update (AdaMuon or AdamW) keeps its moments; a parameter that changes
    update starts from fresh state, since one update's moments mean nothing to the other. The groups' saved
    options (learning rate, betas, ...) are kept, matched by group role. Returns a state dict for an optimizer
    built with ``input_projections``.
    """
    saved = _grouped_parameter_names(model, weight_decay=weight_decay, adam_weight_decay=adam_weight_decay,
                                     input_projections=saved_input_projections)
    target = _grouped_parameter_names(model, weight_decay=weight_decay, adam_weight_decay=adam_weight_decay,
                                      input_projections=input_projections)
    saved_groups = state_dict["param_groups"]
    if [len(names) for _, names in saved] != [len(g["params"]) for g in saved_groups]:
        raise ValueError(
            f"the saved optimizer state does not match input_projections={saved_input_projections!r} for this model "
            f"(group sizes {[len(g['params']) for g in saved_groups]} vs {[len(names) for _, names in saved]})")
    saved_by_name: dict[str, tuple[bool, Any]] = {}
    for (options, names), group in zip(saved, saved_groups):
        for name, index in zip(names, group["params"]):
            saved_by_name[name] = (options["use_muon"], state_dict["state"].get(index))
    options_by_role = {g["role"]: g for g in saved_groups}
    new_state: dict[int, Any] = {}
    new_groups: list[dict[str, Any]] = []
    index = 0
    for options, names in target:
        base = options_by_role.get(options["role"])
        if base is None:
            raise ValueError(f"the saved optimizer state has no {options['role']!r} group")
        indices = []
        for name in names:
            use_muon, state = saved_by_name[name]
            if state is not None and use_muon == options["use_muon"]:
                new_state[index] = state
            indices.append(index)
            index += 1
        new_groups.append({**base, "params": indices})
    return {"state": new_state, "param_groups": new_groups}


class AdaMuon(torch.optim.Optimizer):
    """AdaMuon for the hidden weight matrices, AdamW for everything else, in one optimizer.

    Parameter groups carry ``use_muon``. For a Muon group (2-D parameters only) each step is, per
    matrix, Algorithm 1 of the paper with the reference code's defaults:

        M <- momentum * M + G                        (Nesterov: the direction is G + momentum * M)
        O <- NewtonSchulz(sign(M))                     (bfloat16, ``ns_steps`` iterations)
        V <- momentum * V + (1 - momentum) * O * O     (no bias correction; the rescaling removes it)
        U <- O / (sqrt(V) + eps)
        W <- W - lr * (0.2 * sqrt(m * n) / ||U||_F * U + weight_decay * W)

    The second moment is kept in the parameter's dtype rather than the reference's bfloat16
    buffer. Adam groups run AdamW exactly as ``torch.optim.AdamW`` (decoupled decay,
    bias-corrected moments) with ``betas`` and ``adam_eps``.

    ``lr`` is shared by all groups: the RMS-aligned rescaling makes the AdamW schedule the right
    schedule for the Muon groups too (the paper's point), so the trainer's ``lr: 1`` times the
    piecewise-linear schedule applies unchanged.
    """

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict[str, Any]],
        lr: float = 1.0,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        eps: float = 1e-8,
        betas: tuple[float, float] = (0.9, 0.95),
        adam_eps: float = 1e-8,
        adam_weight_decay: float = 0.01,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"lr must be non-negative, got {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}")
        if ns_steps < 1:
            raise ValueError(f"ns_steps must be at least 1, got {ns_steps}")
        beta1, beta2 = betas
        if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
            raise ValueError(f"betas must be in [0, 1), got {betas}")
        defaults = dict(
            lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps, eps=eps,
            betas=tuple(betas), adam_eps=adam_eps, use_muon=True,
        )
        # An Adam group that states no weight_decay of its own decays at the AdamW rate, not at
        # the Muon rate the group defaults would give it (set before the base class builds groups).
        self.adam_weight_decay = float(adam_weight_decay)
        super().__init__(params, defaults)
        for group in self.param_groups:
            if group["use_muon"]:
                for p in group["params"]:
                    if p.ndim != 2:
                        raise ValueError(
                            f"AdaMuon (use_muon=True) groups take 2-D weight matrices only, got shape "
                            f"{tuple(p.shape)}; put vectors, embeddings and output projections in a "
                            f"use_muon=False group")

    def add_param_group(self, param_group: dict[str, Any]) -> None:  # noqa: D102 (torch API)
        explicit_weight_decay = "weight_decay" in param_group
        super().add_param_group(param_group)
        group = self.param_groups[-1]
        if not group["use_muon"] and not explicit_weight_decay:
            group["weight_decay"] = self.adam_weight_decay

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:  # noqa: D102 (torch API)
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if group["use_muon"]:
                self._muon_step(group)
            else:
                self._adamw_step(group)
        return loss

    def _muon_step(self, group: dict[str, Any]) -> None:
        """The paper's update for every matrix of the group, in the same arithmetic as the
        per-matrix reference but without its launch storm: momentum, sign and second-moment
        updates as foreach kernels, Newton-Schulz once per distinct shape on the stacked
        matrices, and the RMS-aligning scale kept on the device (no host sync per parameter)."""
        lr, weight_decay, momentum = group["lr"], group["weight_decay"], group["momentum"]
        nesterov, ns_steps, eps = group["nesterov"], group["ns_steps"], group["eps"]
        params = [p for p in group["params"] if p.grad is not None]
        if not params:
            return
        for p in params:
            state = self.state[p]
            if not state:
                state["momentum_buffer"] = torch.zeros_like(p)
                state["second_moment"] = torch.zeros_like(p)
        grads = [p.grad for p in params]
        bufs = [self.state[p]["momentum_buffer"] for p in params]
        seconds = [self.state[p]["second_moment"] for p in params]
        torch._foreach_mul_(bufs, momentum)
        torch._foreach_add_(bufs, grads)
        directions = torch._foreach_add(grads, bufs, alpha=momentum) if nesterov else bufs
        signs = torch._foreach_sign(directions)
        orthos: list[Tensor | None] = [None] * len(params)
        by_shape: dict[tuple[int, ...], list[int]] = {}
        for i, sign in enumerate(signs):
            by_shape.setdefault(tuple(sign.shape), []).append(i)
        for indices in by_shape.values():
            stacked = torch.stack([signs[i] for i in indices])
            ortho = newton_schulz_orthogonalize_batched(stacked, steps=ns_steps)
            for j, i in enumerate(indices):
                orthos[i] = ortho[j].to(params[i].dtype)
        orthos_list = [o for o in orthos if o is not None]
        torch._foreach_mul_(seconds, momentum)
        torch._foreach_addcmul_(seconds, orthos_list, orthos_list, value=1.0 - momentum)
        denoms = torch._foreach_sqrt(seconds)
        torch._foreach_add_(denoms, eps)
        updates = torch._foreach_div(orthos_list, denoms)
        norms = torch._foreach_norm(updates)
        if weight_decay != 0.0:
            torch._foreach_mul_(params, 1.0 - lr * weight_decay)
        for p, update, norm in zip(params, updates, norms):
            update.mul_(_RMS_TARGET * math.sqrt(p.shape[0] * p.shape[1]) / (norm + eps))
        torch._foreach_add_(params, updates, alpha=-lr)

    def _adamw_step(self, group: dict[str, Any]) -> None:
        """AdamW for the group, torch's own arithmetic, as foreach kernels over the parameters
        that share a step count (all of them, in the usual run)."""
        lr, weight_decay, eps = group["lr"], group["weight_decay"], group["adam_eps"]
        beta1, beta2 = group["betas"]
        params = [p for p in group["params"] if p.grad is not None]
        if not params:
            return
        by_step: dict[int, list[Tensor]] = {}
        for p in params:
            state = self.state[p]
            if not state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
            by_step.setdefault(state["step"], []).append(p)
        for t, ps in by_step.items():
            grads = [p.grad for p in ps]
            exp_avgs = [self.state[p]["exp_avg"] for p in ps]
            exp_avg_sqs = [self.state[p]["exp_avg_sq"] for p in ps]
            if weight_decay != 0.0:
                torch._foreach_mul_(ps, 1.0 - lr * weight_decay)
            torch._foreach_lerp_(exp_avgs, grads, 1.0 - beta1)
            torch._foreach_mul_(exp_avg_sqs, beta2)
            torch._foreach_addcmul_(exp_avg_sqs, grads, grads, value=1.0 - beta2)
            bias_correction1 = 1.0 - beta1 ** t
            bias_correction2 = 1.0 - beta2 ** t
            denoms = torch._foreach_sqrt(exp_avg_sqs)
            torch._foreach_div_(denoms, math.sqrt(bias_correction2))
            torch._foreach_add_(denoms, eps)
            torch._foreach_addcdiv_(ps, exp_avgs, denoms, value=-lr / bias_correction1)


def build_optimizer(spec: dict[str, Any], model: nn.Module) -> torch.optim.Optimizer:
    """Build the optimizer a train.yaml ``optimizer`` block describes, for ``model``.

    ``name: AdaMuon`` assigns the model's parameters by role (``adamuon_param_groups``); its
    ``input_projections`` key selects the grouping (default ``"adamw"``, the grouping every model trained before
    ``ROLE_RULE`` used, so their configs resume and reproduce unchanged; a fresh run must set ``"adamuon"``, see
    ``flash_ansr.train.train.FRESH_RUN_TRAIN_SETTINGS``). The built optimizer records the value as
    ``input_projections``. Every other name is looked up in ``torch.optim`` and ``torch_optimizer`` and gets
    ``model.parameters()``.
    """
    name = spec["name"]
    kwargs = dict(spec.get("kwargs", {}))
    if name == "AdaMuon":
        weight_decay = float(kwargs.pop("weight_decay", 0.1))
        adam_weight_decay = float(kwargs.pop("adam_weight_decay", 0.01))
        input_projections = str(kwargs.pop("input_projections", INPUT_PROJECTIONS_LEGACY))
        groups = adamuon_param_groups(model, weight_decay=weight_decay, adam_weight_decay=adam_weight_decay,
                                      input_projections=input_projections)
        optimizer = AdaMuon(groups, weight_decay=weight_decay, adam_weight_decay=adam_weight_decay, **kwargs)
        optimizer.input_projections = input_projections
        return optimizer
    return get_optimizer(name, params=model.parameters(), **kwargs)


def get_optimizer(name: str, *args: Any, **kwargs: Any) -> torch.optim.Optimizer:
    """Instantiate an optimiser by ``name`` from this module, ``torch.optim`` or ``torch_optimizer``."""
    if name == "AdaMuon":
        return AdaMuon(*args, **kwargs)
    if hasattr(torch.optim, name):
        return getattr(torch.optim, name)(*args, **kwargs)
    if hasattr(torch_optimizer, name):
        return getattr(torch_optimizer, name)(*args, **kwargs)
    raise NotImplementedError(f"Optimizer {name} not found in torch.optim or torch_optimizer")
