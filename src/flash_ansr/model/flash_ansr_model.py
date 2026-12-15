"""The :class:`FlashANSRModel` transformer backbone and its decoding routines."""
import os
import warnings
from typing import Any, Callable, Literal, Tuple, TypeAlias, cast

import numpy as np
import torch

from flash_ansr.utils.numeric import NUMERIC_DTYPE
from flash_ansr.utils.weights import load_weights, save_weights
from torch import nn
from tqdm import tqdm

from simplipy import SimpliPyEngine
from simplipy.compat import IncompatibleArtifactError

from flash_ansr.utils.config_io import load_config, save_config
from flash_ansr.utils.paths import substitute_root_path
from flash_ansr.utils.skeleton import (
    NonFiniteExpressionError, record_non_finite_drop, simplify_realized)
from flash_ansr.model.tokenizer import Tokenizer
from flash_ansr.removed import NEVER_RELEASED, PIN_0202, T8_ERA_PIN, refuse_changed, refuse_removed
from flash_ansr.model.pre_encoder import IEEE754PreEncoder
from flash_ansr.preprocessing import FlashANSRPreprocessor, PromptPrefix
from flash_ansr.model.encoders import SetTransformer
from flash_ansr.model.decoders import TransformerDecoder
from flash_ansr.model.decoders.static_kv import StaticKVCache, StepGraphs
from flash_ansr.utils.generation import validate_simplify


ValueFunction: TypeAlias = Callable[[Tuple[int, ...]], float]
TerminalFunction: TypeAlias = Callable[[Tuple[int, ...]], bool]

# The install that loads models trained with SimpliPy 0.14's rules, such as the published v25.0-T8 models.
LEGACY_ENGINE_INSTALL = 'pip install "flash-ansr==0.19.1" "simplipy==0.14.8"'

# Prompt options that were removed, refused by name when set (see :mod:`flash_ansr.removed`).
REMOVED_PROMPT_KEYS: dict[str, str] = {
    "hypothesize": "hypothesized complexity (the <hypothesize> boundary) was removed; the stated complexity "
                   "stays; " + T8_ERA_PIN,
    "mask": "the mask modes (<mask_all>, <mask_fittable>) were removed: in the one output format every free "
            "parameter is a <constant>; " + T8_ERA_PIN,
}


def engine_refusal_message(engine: Any, refusal: Exception) -> str:
    """What to do when SimpliPy refuses a model's engine: SimpliPy's reason, then the install the model needs.

    SimpliPy's own message may suggest loading another engine instead. For a model that is the wrong fix: a model
    is trained with one engine's canonical forms, and under another engine's rules it gives other answers. So the
    message names the install that loads the engine the model was trained with.
    """
    import simplipy
    import flash_ansr
    return (f"{refusal}\n\nThis model was trained with the SimpliPy engine {engine!r}, which simplipy "
            f"{simplipy.__version__} (flash-ansr {flash_ansr.__version__}) does not load. A model gives its answers "
            f"only with the engine it was trained with, so do not load another engine for it. Models trained with "
            f"SimpliPy 0.14's rules, such as the published v25.0-T8 models, load with:\n    {LEGACY_ENGINE_INSTALL}")


def shape_logits(logits: torch.Tensor, top_k: int, top_p: float, temperature: float) -> torch.Tensor:
    """The logits of the sampling distribution: top-k, then temperature, then top-p (nucleus), each removing tokens
    with -inf. Out of place: the caller's logits stay as they were. (The cached sampler broadcasts one prefill's
    logits to every mini-batch as a stride-0 view; shaped in place, the first mini-batch shaped them for all the
    others, which then scored their first token from shaped logits, or the write raised.)"""
    if top_k > 0:
        top_k_val = min(top_k, logits.size(-1))
        logits = logits.masked_fill(logits < torch.topk(logits, top_k_val, dim=1)[0][..., -1, None], -float('inf'))
    if temperature != 1.0:
        logits = logits / temperature
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_to_remove = cumulative_probs > top_p
        sorted_to_remove[..., 1:] = sorted_to_remove[..., :-1].clone()
        sorted_to_remove[..., 0] = 0
        logits = logits.masked_fill(sorted_to_remove.scatter(1, sorted_indices, sorted_to_remove), -float('inf'))
    return logits


# Engagement counter for the static-decode path: incremented every time `_sample_top_kp_static` runs.
# Gates read this to PROVE the static path actually engaged (vs `static_decode` silently failing to
# propagate through generate()'s arms -> dynamic fallback, which would false-pass a quality/equality gate
# as dynamic-vs-dynamic). This is the assertion gate_overlap.py enforces via `_overlap_supported()`.
STATIC_DECODE_CALL_COUNT = 0

# Global kill-switch for the deployed static-decode default (default ON, 2026-06-24). When True,
# `static_decode=None` (the config/library default) resolves to static iff the model is capable AND the
# decode is MULTI-chunk (the resolved static batch < draws) -- see `_resolve_static_decode`. Set False to
# force the dynamic path everywhere. RATIONALE: the cross-GPU SPEED grid (consumer Turing/Ampere + datacenter
# A100/H100/H200) showed static wins in the multi-chunk regime on EVERY measured card; the only losses are
# single-chunk small-model cells, which the `batch < draws` predicate excludes by construction. So this one
# runtime predicate replaces the old per-(scale,c) enable table + scale-class/c-band + hardware gate -- the
# regime is computed from each card's own free VRAM, so it is hardware-general with no table to maintain.
# (Was _DEPLOYED_STATIC_DEFAULT.) See PREREG_overlap_default_and_static_global.md + INFERENCE_SPEED_FINDINGS.md.
_DEPLOYED_STATIC_ENABLED = True

# The runtime spill-guard trips when a static-decode chunk's live ALLOCATED working set exceeds this
# fraction of the card's physical memory. Set near the physical limit: the auto chunk size
# (suggest_batch_size_dims) is already conservative (~0.7 of FREE), so this is a backstop for an explicit
# oversized batch, not a second-guess of the cap. 0.9 of FREE passes the validated static b256 (~9.5 GB
# transient of ~18.6 free) with margin and trips on a gross over-budget chunk.
_VRAM_GUARD_FRACTION = 0.9

_PIN_0202 = PIN_0202
_NEVER_RELEASED = NEVER_RELEASED
#: Architecture options that were removed, each with where a model that used it still runs. A config that sets one
#: to true is refused (from_config); false, as older configs write it, is ignored.
REMOVED_MODEL_KEYS: dict[str, str] = {
    "decoder_use_xsa_self_attn": "exclusive self-attention was removed; " + _PIN_0202,
    "decoder_self_attn_gate": "attention output gates were removed; " + _PIN_0202,
    "decoder_cross_attn_gate": "attention output gates were removed; " + _PIN_0202,
    "decoder_attn_qk_norm": "QK-norm was removed; " + _NEVER_RELEASED,
    "encoder_attn_gate": "attention output gates were removed; " + _NEVER_RELEASED,
    "encoder_attn_qk_norm": "QK-norm was removed; " + _NEVER_RELEASED,
}

#: Options that have one value now, each with that value. A config that writes the value is accepted and the key
#: ignored; any other value is refused by name (from_config); an absent key means the value.
FIXED_MODEL_SETTINGS: dict[str, Any] = {
    # every input number reaches the encoder and the numeric channel as its 64 IEEE-754 bits
    "pre_encoder_bits": 64,
    # a token without a number adds no numeric embedding
    "sanitize_input_num": True,
    # an input the encoder is not given reads as all-zero bits
    "encoder_absent_inputs": "zero",
    # every encoder attention block is pre-norm with mask-aware RMS set norms, which read a padded set's valid rows
    "encoder_attn_norm": "rms_set",
    "encoder_ffn_norm": "rms_set",
    "encoder_output_norm": "rms_set",
    "encoder_block_norm_position": "pre",
    "encoder_mask_query_norms": True,
    # the head has no LayerNorm before the logit projection and runs in float32 outside autocast
    "head_pre_logits_norm": False,
    "head_fp32": True,
    # the model carries the learned unconditioned memory (null_memory), initialized from its own generator
    "optional_condition": True,
    "null_memory_init_seed": 0,
    # every decoder block is pre-norm with RMSNorm, RoPE on self-attention only, and cross-attends to the memory,
    # which is RMS-normalized once
    "decoder_block_self_attn_norm": "rms",
    "decoder_block_cross_attn_norm": "rms",
    "decoder_block_ffn_norm": "rms",
    "decoder_cross_attn_kv_norm": "rms",
    "decoder_output_norm": "rms",
    "decoder_block_norm_position": "pre",
    "decoder_use_rope_self_attn": True,
    "decoder_use_rope_cross_attn": False,
    "decoder_data_mode": "cross_attention",
    "decoder_data_norm": "rms",
}

#: The width of the bit encoding of every input number, the numeric dtype's.
PRE_ENCODER_BITS = 64
#: The seed of the local generator that initializes the learned unconditioned memory (``null_memory``).
NULL_MEMORY_INIT_SEED = 0

# Per-row pad the spill-guard uses, DELIBERATELY LARGER than suggest_batch_size_dims's cap overhead (1.6)
# so the guard is an INDEPENDENT backstop: a guard self-consistent with the cap could never catch a cap
# under-estimate. At 2.0 the guard passes the validated static b256 but trips b384+ (the measured spill
# onset) -- tighter than the cap, looser than reality, exactly a backstop.
_GUARD_OVERHEAD = 2.0

# The static decode's self-attention reads only the slots [0, live) that hold some row's tokens; live is rounded up to
# a multiple of _LIVE_SLOT_BUCKET, so a step's shapes repeat and a CUDA graph per shape can replay them. At fewer than
# _LIVE_BUCKET_ROWS rows the multiple grows as the rows shrink (32 x 128 // rows slots), so a step never reads more than
# about 32 x 128 slot-rows past what it needs, and few-row steps, where a graph pays most, come in fewer shapes.
_LIVE_SLOT_BUCKET = 32
_LIVE_BUCKET_ROWS = 128

# Once the queue of draws is empty, the static decode steps only the rows still holding a draw, rounded up to a power
# of two, but never fewer rows than this: below it a step costs about the same at any row count.
_TAIL_MIN_ROWS = 32


class FlashANSRModel(nn.Module):
    """Transformer backbone that maps ``(X, y)`` data to expression-token sequences.

    Couples a :class:`~flash_ansr.model.encoders.SetTransformer` set encoder (fed by an IEEE-754
    bit pre-encoder) with an autoregressive :class:`~flash_ansr.model.decoders.TransformerDecoder`,
    and exposes the top-k-p sampling routine used to generate candidate
    expression skeletons. Every decoder block cross-attends to the encoder memory.
    """

    def __init__(
        self,
        simplipy_engine: SimpliPyEngine,
        tokenizer: Tokenizer,

        pre_encoder_noise_scale: float,

        encoder_max_n_variables: int,
        encoder_dim: int = 512,
        encoder_n_heads: int = 8,
        encoder_n_isab: int = 2,
        encoder_n_sab: int = 1,
        encoder_n_inducing_points: int = 32,
        encoder_n_seeds: int = 1,
        encoder_ffn_hidden_dim: int = 2048,
        encoder_dropout: float = 0.1,

        decoder_input_dim: int = 512,
        decoder_model_dim: int = 512,
        decoder_n_layers: int = 6,
        decoder_n_heads: int = 8,
        decoder_max_seq_len: int = 4096,
        decoder_ffn_hidden_dim: int = None,
        decoder_dropout: float = 0.1,

        use_checkpointing: bool = False,

        outlier_head: bool = False,

        encoder_error_bars: bool = False,
        trained_with_missing_values: bool = False,
    ) -> None:
        super().__init__()

        self.simplipy_engine = simplipy_engine
        self.tokenizer = tokenizer
        self.encoder_max_n_variables = encoder_max_n_variables

        # Error bars (flash_ansr.data.error_bars): each point carries [x, y, lower bars, upper bars],
        # three columns per coordinate, NaN where no bar is given. Off by default: older checkpoints load unchanged.
        self.encoder_error_bars = bool(encoder_error_bars)
        self.encoder_data_columns = encoder_max_n_variables * (3 if self.encoder_error_bars else 1)

        # Absent inputs (an unused column, an absent error bar, a missing value): every input number is ±1 bits when
        # its value is known and all zeros when it is not, NaN being the one spelling of "not known" upstream.
        # A record of the training data, not a setting: whether the encoder was trained on instances with missing
        # values (the dataset's missing_values prior). The trainer writes it into each checkpoint's model.yaml
        # (record_trained_with_missing_values); fit() takes NaN in X only from a model that has it.
        self.trained_with_missing_values = bool(trained_with_missing_values)
        self.pre_encoder = IEEE754PreEncoder(
            input_size=self.encoder_data_columns, bits=PRE_ENCODER_BITS, absent_as_zero=True)

        # The numeric channel: a token's number as its bits. A token without a number (NaN) gets no numeric
        # embedding at all (see forward), so its bits are never read.
        self.pre_encoder_numeric_tokens = IEEE754PreEncoder(input_size=1, bits=PRE_ENCODER_BITS)
        self.pre_encoder_noise_scale = pre_encoder_noise_scale
        self.numeric_embedding = nn.Linear(self.pre_encoder_numeric_tokens.output_size, decoder_input_dim)

        self.encoder = SetTransformer(
            input_dim=self.pre_encoder.output_size,
            output_dim=None,
            model_dim=encoder_dim,
            n_heads=encoder_n_heads,
            n_isab=encoder_n_isab,
            n_sab=encoder_n_sab,
            n_inducing_points=encoder_n_inducing_points,
            n_seeds=encoder_n_seeds,
            ffn_hidden_dim=encoder_ffn_hidden_dim,
            dropout=encoder_dropout,
            use_checkpointing=use_checkpointing,
        )

        if self.encoder.output_dim != decoder_model_dim:
            decoder_input_dim = self.encoder.output_dim

        self._configured_decoder_max_seq_len = int(decoder_max_seq_len)

        self.decoder = TransformerDecoder(
            vocab_size=len(tokenizer),
            input_dim=decoder_input_dim,
            model_dim=decoder_model_dim,
            n_layers=decoder_n_layers,
            n_heads=decoder_n_heads,
            max_seq_len=decoder_max_seq_len,
            ffn_hidden_dim=decoder_ffn_hidden_dim,
            dropout=decoder_dropout,
            use_checkpointing=use_checkpointing,
        )

        # The next-token head: an MLP and the logit projection, with no LayerNorm between them. A norm there
        # carries the loss-flat logit-offset drift in its own gain and bias instead of removing it; the z-loss is
        # the restoring force, and decoder.output_norm bounds the activations the head reads. The head runs in
        # float32 under mixed precision (see _logits): a bf16 logit at |logit| ~ 24 has a resolution of 0.125,
        # which the cross-entropy, the z-loss and the sampling temperature all see.
        self.next_token_head = nn.Sequential(
            nn.Linear(decoder_model_dim, decoder_model_dim),
            nn.GELU(),
            nn.Dropout(p=decoder_dropout),
            nn.Linear(decoder_model_dim, len(self.tokenizer)))

        # Per-point outlier head (noise mixture): a small MLP over the encoder's post-ISAB
        # per-point representations (pre-pooling), trained with BCE against the source's
        # generative contamination labels. Created ONLY when enabled, so existing
        # checkpoints/configs load unchanged. The representations are captured during the
        # SAME encoder pass that builds the memory (never a recompute) -- see _create_memory.
        self.outlier_head: nn.Sequential | None = None
        if outlier_head:
            self.outlier_head = nn.Sequential(
                nn.Linear(encoder_dim, encoder_dim),
                nn.GELU(),
                nn.Linear(encoder_dim, 1))
        # The per-point representations the outlier head reads, captured in _create_memory.
        self.point_representations: torch.Tensor | None = None

        self.preprocessor = FlashANSRPreprocessor(simplipy_engine=simplipy_engine, tokenizer=tokenizer)

        self.memory: torch.Tensor | None = None

        # The learned unconditioned memory (classifier-free guidance). `forward` takes a per-example
        # `condition_mask` (True = conditioned: the (X, y) encoder memory; False = unconditioned: `null_memory`).
        # The data marks each example, and training and inference treat it alike (no self.training gating, not a
        # train-time dropout). `null_memory` is initialized from a local generator, so building it consumes no
        # global RNG.
        _null_gen = torch.Generator(device="cpu").manual_seed(NULL_MEMORY_INIT_SEED)
        null_init = torch.randn(1, encoder_n_seeds, self.encoder.output_dim, generator=_null_gen) * 0.01
        self.null_memory = nn.Parameter(null_init)

    @property
    def device(self) -> torch.device:
        """The device on which the model's parameters currently reside."""
        return next(self.parameters()).device

    @property
    def n_params(self) -> int:
        """The total number of trainable (``requires_grad``) parameters in the model."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @property
    def decoder_max_seq_len(self) -> int:
        """Return the configured maximum decoder sequence length."""
        if hasattr(self, '_configured_decoder_max_seq_len'):
            return int(self._configured_decoder_max_seq_len)

        rope = getattr(getattr(self, 'decoder', None), 'rope', None)
        if rope is None or not hasattr(rope, 'max_seq_len'):
            raise AttributeError("Decoder does not expose a rotary embedding max_seq_len")

        return int(getattr(rope, 'max_seq_len'))

    def supports_static_decode(self) -> tuple[bool, str]:
        """Whether the static-shape decode path (`_sample_top_kp_static`) is faithful for THIS model.

        Returns ``(ok, reason)``; ``reason`` names the first failing precondition (empty when ok). The
        static path was VALIDATED (greedy bit-identical + stochastic-logit gate) for the decoder's one
        form: every layer pre-norm, RoPE on self-attention, none on cross-attention. This is a POSITIVE,
        every-layer capability gate on that form. Pure attribute reads; the deployed default and the
        cert harness both gate on this."""
        decoder = getattr(self, 'decoder', None)
        if decoder is None or not getattr(decoder, 'layers', None):
            return False, "no decoder layers"
        try:
            if not (self.decoder_max_seq_len and self.decoder_max_seq_len > 0):
                return False, "decoder_max_seq_len not positive/finite"
        except AttributeError:
            return False, "decoder_max_seq_len unavailable"
        for i, layer in enumerate(decoder.layers):
            sa = getattr(layer, 'self_attention', None)
            ca = getattr(layer, 'cross_attention', None)
            if sa is None:
                return False, f"layer {i} missing self attention"
            if ca is None:
                return False, f"layer {i} missing cross attention"
            if not getattr(sa, 'use_rope', False):
                return False, f"layer {i} self-attention has no RoPE (static applies it unconditionally)"
            if ca is not None and getattr(ca, 'use_rope', False):
                return False, f"layer {i} cross-attention uses RoPE (static drops it)"
        return True, ""

    def _resolve_static_decode(self, static_decode: bool | None, draws: int | None = None,
                               static_batch: int | None = None) -> bool:
        """Resolve the tri-state `static_decode` to a concrete bool.

        Explicit ``True`` on an unsupported model -> warn + fall back to dynamic (never let a deployed
        library raise from an opt-in speed flag; the inside-`_sample_top_kp_static` raises remain a hard
        backstop). Explicit ``False`` -> dynamic (direct callers needing the dynamic path's activation hooks
        -- recorder / interventions -- pass ``False``). ``None`` (the config/library default) resolves via
        the MULTI-CHUNK regime predicate: static iff the model is capable AND the global kill-switch
        (`_DEPLOYED_STATIC_ENABLED`) is on AND the decode spans multiple chunks (``static_batch < draws``).
        The cross-GPU SPEED grid (2026-06-24) showed static wins in the multi-chunk regime on every measured
        GPU class (consumer + datacenter); the only losses are single-chunk small-model cells, which this
        predicate excludes by construction -- so one runtime test replaces the old per-(scale,c) table +
        hardware gate. ``static_batch`` is the chunk batch the static path WOULD use (resolved by the caller,
        who threads the SAME value into the decode); ``None`` (direct callers / CPU / unknown) falls through
        to dynamic, the validated path."""
        if static_decode is not None:
            if static_decode:
                ok, reason = self.supports_static_decode()
                if not ok:
                    warnings.warn(f"static_decode=True requested but unsupported ({reason}); using dynamic path")
                    return False
                return True
            return False
        # None (deployed default): capability AND kill-switch AND the multi-chunk regime (batch < draws).
        ok, _ = self.supports_static_decode()
        if not (ok and _DEPLOYED_STATIC_ENABLED):
            return False
        if draws is None or static_batch is None:   # regime undeterminable -> dynamic (validated path)
            return False
        return int(static_batch) < int(draws)        # multi-chunk -> static

    def output_projections(self) -> list[nn.Linear]:
        """The output heads' final projections: the one exception to the optimizer role rule
        (``flash_ansr.train.optimizers.ROLE_RULE``), which puts every other dense linear map on AdaMuon."""
        heads: list[nn.Linear] = [self.next_token_head[-1]]
        if self.outlier_head is not None:
            heads.append(self.outlier_head[-1])
        return heads

    @classmethod
    def from_config(cls, config: dict[str, Any] | str) -> "FlashANSRModel":
        """Instantiate a model from a config dict or a path to a config file.

        Parameters
        ----------
        config : dict[str, Any] or str
            A configuration mapping, or a path to a YAML config file. A top-level ``"model"``
            key is unwrapped if present.

        Returns
        -------
        FlashANSRModel
            The constructed model (with freshly initialised weights).

        Raises
        ------
        KeyError
            If the resolved config is missing any required constructor key.
        """
        config_ = load_config(config)

        if "model" in config_.keys():
            config_ = config_["model"]

        # Validate the required keys up front so a missing/renamed field yields one clear, actionable
        # error instead of an opaque bare KeyError from deep inside the constructor call below. Keys
        # read via .get(...) with a default (outlier_head, encoder_error_bars, ...) are
        # intentionally NOT required here.
        required_keys: tuple[str, ...] = (
            "simplipy_engine", "tokenizer", "pre_encoder_noise_scale",
            "encoder_max_n_variables", "encoder_dim", "encoder_n_heads", "encoder_n_isab",
            "encoder_n_sab", "encoder_n_inducing_points", "encoder_n_seeds", "encoder_ffn_hidden_dim",
            "encoder_dropout",
            "decoder_input_dim", "decoder_model_dim", "decoder_n_layers", "decoder_n_heads",
            "decoder_max_seq_len", "decoder_ffn_hidden_dim", "decoder_dropout", "use_checkpointing",
        )
        # A removed architecture option is refused by name when a config turns it on: building the model without it
        # would silently be a different model. Set to false (as older configs write it), the key is ignored.
        enabled_removed = [key for key in REMOVED_MODEL_KEYS if config_.get(key, False)]
        if enabled_removed:
            raise ValueError("; ".join(f"model config sets {key}: true, but {REMOVED_MODEL_KEYS[key]}"
                                       for key in enabled_removed))
        refuse_changed(config_, FIXED_MODEL_SETTINGS, where="model config")
        missing_keys = [key for key in required_keys if key not in config_]
        if missing_keys:
            raise KeyError(
                f"FlashANSRModel config is missing required key(s): {missing_keys}. This usually means "
                f"the model config is incomplete or from an incompatible flash-ansr version. "
                f"Present keys: {sorted(config_.keys())}."
            )

        if isinstance(config, str) and isinstance(config_["simplipy_engine"], str):
            if config_["simplipy_engine"].startswith('.'):
                config_["simplipy_engine"] = os.path.join(os.path.dirname(config), config_["simplipy_engine"])

        try:
            simplipy_engine = SimpliPyEngine.load(config_["simplipy_engine"], install=True)
        except IncompatibleArtifactError as refusal:
            raise IncompatibleArtifactError(engine_refusal_message(config_["simplipy_engine"], refusal)) from refusal
        tokenizer = Tokenizer.from_config(config_["tokenizer"])

        return cls(
            simplipy_engine=simplipy_engine,
            tokenizer=tokenizer,

            pre_encoder_noise_scale=config_["pre_encoder_noise_scale"],

            encoder_max_n_variables=config_["encoder_max_n_variables"],
            encoder_dim=config_["encoder_dim"],
            encoder_n_heads=config_["encoder_n_heads"],
            encoder_n_isab=config_["encoder_n_isab"],
            encoder_n_sab=config_["encoder_n_sab"],
            encoder_n_inducing_points=config_["encoder_n_inducing_points"],
            encoder_n_seeds=config_["encoder_n_seeds"],
            encoder_ffn_hidden_dim=config_["encoder_ffn_hidden_dim"],
            encoder_dropout=config_["encoder_dropout"],

            decoder_input_dim=config_["decoder_input_dim"],
            decoder_model_dim=config_["decoder_model_dim"],
            decoder_n_layers=config_["decoder_n_layers"],
            decoder_n_heads=config_["decoder_n_heads"],
            decoder_max_seq_len=config_["decoder_max_seq_len"],
            decoder_ffn_hidden_dim=config_["decoder_ffn_hidden_dim"],
            decoder_dropout=config_["decoder_dropout"],

            use_checkpointing=config_["use_checkpointing"],

            outlier_head=config_.get("outlier_head", False),

            encoder_error_bars=config_.get("encoder_error_bars", False),
            trained_with_missing_values=config_.get("trained_with_missing_values", False),
        )

    def _logits(self, decoder_output: torch.Tensor) -> torch.Tensor:
        """The next-token logits from the decoder's output.

        The head (its MLP and the logit projection) runs outside autocast in the dtype of its own
        weights -- float32 under mixed-precision training, where the trunk runs in bf16 -- so the
        logits the loss, the z-loss and the sampler see carry float32 resolution.
        """
        weight_dtype = self.next_token_head[-1].weight.dtype
        with torch.autocast(device_type=decoder_output.device.type, enabled=False):
            return self.next_token_head(decoder_output.to(weight_dtype))

    def _create_memory(self, data: torch.Tensor, data_attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        if data.ndim != 3:
            data = data.unsqueeze(0)

        # Pre-process input data
        data_pre_encodings: torch.Tensor = self.pre_encoder(data)
        B, M, D, E = data_pre_encodings.size()
        # Read-and-trust was how a scrambled pre-encoding stayed invisible: D and E come off the
        # tensor, so a pre-encoder whose width disagrees with this model's is absorbed silently.
        # Check them against what this model was BUILT for.
        if D != self.encoder_data_columns or E != self.pre_encoder.encoding_size:
            raise ValueError(
                f"pre-encoding shape (D={D}, E={E}) disagrees with the model "
                f"(encoder_max_n_variables={self.encoder_max_n_variables}, "
                f"encoder_error_bars={self.encoder_error_bars}, "
                f"pre_encoder.encoding_size={self.pre_encoder.encoding_size}). A dtype/width "
                f"mismatch upstream reshapes rather than converts; refusing to encode.")

        # If in training, add a small amount of noise to the pre-encodings for regularization. Absent inputs stay
        # exactly zero, as inference sees them.
        if self.training:
            noise = torch.randn_like(data_pre_encodings) * self.pre_encoder_noise_scale
            noise = noise * (data_pre_encodings != 0)
            data_pre_encodings = data_pre_encodings + noise

        # Encoder forward pass; with the outlier head enabled, the per-point (pre-pooling)
        # representations are captured from the SAME pass -- no recompute.
        flat_pre_encodings = data_pre_encodings.view(B, M, D * E)
        if self.outlier_head is not None:
            memory, self.point_representations = self.encoder(
                flat_pre_encodings, data_attn_mask, return_point_representations=True)
        else:
            memory = self.encoder(flat_pre_encodings, data_attn_mask)

        if memory.ndim > 3:
            memory = memory.view(B, -1, memory.size(-1))

        return memory

    def forward(self, input_tokens: torch.Tensor, data: torch.Tensor | None, input_num: torch.Tensor | None = None, memory: torch.Tensor | None = None, data_attn_mask: torch.Tensor | None = None, condition_mask: torch.Tensor | None = None, past_key_values: list | None = None, use_cache: bool = False) -> torch.Tensor | tuple[torch.Tensor, list]:
        """Compute next-token logits for ``input_tokens`` conditioned on the ``(X, y)`` support set.

        Encoder memory is taken from ``memory`` if given, otherwise built from ``data`` (or reused
        from a previous call). ``condition_mask`` enables classifier-free routing between the data
        memory and the learned null memory on optional-condition models.

        Parameters
        ----------
        input_tokens : torch.Tensor
            The decoder input token indices.
        data : torch.Tensor or None
            The ``(X, y)`` support set to encode into memory; may be ``None`` when ``memory`` is
            supplied or memory was set on a previous call.
        input_num : torch.Tensor, optional
            Numeric values aligned with ``input_tokens`` for the numeric embedding.
        memory : torch.Tensor, optional
            Precomputed encoder memory, bypassing re-encoding of ``data``.
        data_attn_mask : torch.Tensor, optional
            Attention mask over the support set when building memory.
        condition_mask : torch.Tensor, optional
            Per-example boolean mask selecting data memory (True) vs the learned null memory
            (False); only valid on optional-condition models.
        past_key_values : list, optional
            Cached decoder key/value states for incremental decoding.
        use_cache : bool, optional
            If True, also return updated key/value caches. Defaults to False.

        Returns
        -------
        torch.Tensor or tuple[torch.Tensor, list]
            The next-token logits, or ``(logits, past_key_values)`` when ``use_cache`` is True.
        """
        if memory is not None:
            # Never register a passed nn.Parameter (e.g. `null_memory`)
            # as the 'memory' attribute: nn.Module.__setattr__ would move it into `_parameters` and the
            # next plain-tensor forward would raise. A detached view keeps the cross-attention math
            # identical (inference reads memory read-only; the train-time null routing uses torch.where
            # on `null_memory` directly, never this assignment).
            self.memory = memory.detach() if isinstance(memory, nn.Parameter) else memory
        elif data is not None:
            self.memory = self._create_memory(data, data_attn_mask)
        elif self.memory is None:
            raise ValueError("Either `data` or `memory` must be provided for the first forward pass.")

        # Optional-condition routing (classifier-free guidance): per example, keep the (X, y) encoder
        # memory where `condition_mask` is True and substitute the learned `null_memory` where it is
        # False (unconditioned). DATA-DRIVEN and applied in BOTH train and inference (no self.training
        # gate) -- this is the first-class optional condition, NOT a train-time dropout. `torch.where`
        # routes gradients to the encoder for conditioned rows and to `null_memory` for unconditioned
        # rows. `condition_mask=None` -> every example conditioned (backward-compatible default).
        if condition_mask is not None:
            cm = condition_mask.to(device=self.memory.device, dtype=torch.bool).view(-1, 1, 1)
            self.memory = torch.where(cm, self.memory, self.null_memory.to(self.memory.dtype))

        # Add numeric token logic back
        # The new TransformerDecoder handles embedding and positional encoding internally.
        # We need to pass the numeric embeddings to it.
        if input_num is not None:
            input_num_pre_encodings = self.pre_encoder_numeric_tokens(input_num)
            numeric_embeddings = self.numeric_embedding(input_num_pre_encodings)
            if numeric_embeddings.dim() == 4 and numeric_embeddings.size(-2) == 1:
                numeric_embeddings = numeric_embeddings.squeeze(-2)
            # NaN marks "no number at this position". Detected on the RAW values: the bit pre-encoder maps NaN to
            # a valid ±1 pattern. The embedding OUTPUT is zeroed, not the input bits: numeric_embedding has a bias,
            # so a zeroed bit-vector would still add a learned constant.
            payload_mask = ~torch.isnan(input_num)
            if payload_mask.dim() == numeric_embeddings.dim():
                numeric_embeddings = numeric_embeddings * payload_mask
            else:
                numeric_embeddings = numeric_embeddings * payload_mask.unsqueeze(-1)
        else:
            numeric_embeddings = None

        # Pass both symbolic and numeric inputs to the decoder
        # This requires modifying the decoder's forward method, but for this refactor,
        # we'll handle the combination here before calling the decoder.
        # The new TransformerDecoder's forward method needs to be modified to accept this.
        # For this refactoring, we'll assume a new argument `numeric_embeddings` is added.
        # However, the provided `TransformerDecoder` code doesn't support this.
        # A simple solution is to add the numeric embeddings to the symbolic embeddings
        # before passing them to the decoder.
        decoder_output = self.decoder(tokens=input_tokens, encoder_memory=self.memory, extra_parallel_embeddings=numeric_embeddings, past_key_values=past_key_values, use_cache=use_cache)

        if use_cache:
            decoder_output, new_past_key_values = decoder_output
            logits = self._logits(decoder_output)
            return logits, new_past_key_values

        logits = self._logits(decoder_output)

        # Removed numeric head as it is not present in the new Decoder structure
        return logits

    def _shared_prefill(
        self,
        prefix_ids: torch.Tensor,
        input_num: torch.Tensor | None,
        memory: torch.Tensor,
    ) -> tuple[torch.Tensor, list] | None:
        """Prefill ONCE for a batch of identical rows, or ``None`` when the rows differ.

        The sampler decodes ``draws`` rows of one problem: every row starts from the same token prefix
        (``<bos>`` and the task tags), the same numeric channel and the same encoder memory, so the prefill
        hidden states and K/V are identical across rows. Computing them for one row and broadcasting is
        what makes the prefix decoder's data positions cost what cross-attention's cached memory K/V cost:
        once per problem, not once per candidate. The caller expands the returned logits and cache to its
        batch with ``_expand_prefill``. Batched and single-row matmuls may pick different kernels, so the
        result agrees with the per-row prefill to float tolerance, not bit for bit."""
        if memory.shape[0] != 1 or prefix_ids.shape[0] == 1:
            return None
        if not torch.equal(prefix_ids, prefix_ids[:1].expand_as(prefix_ids)):
            return None
        if input_num is not None and not torch.equal(input_num, input_num[:1].expand_as(input_num)):
            return None
        out = self.forward(prefix_ids[:1], None, input_num=None if input_num is None else input_num[:1], memory=memory, use_cache=True)
        assert isinstance(out, tuple)
        return out

    @staticmethod
    def _expand_prefill(logits: torch.Tensor, cache: list, batch: int) -> tuple[torch.Tensor, list]:
        """Stride-0 views of a single-row prefill for ``batch`` rows (no copy; every consumer -- the
        active-row gather, the cat-grow step, the static cache seeding -- materializes what it needs)."""
        return (
            logits.expand(batch, -1, -1),
            [((k.expand(batch, -1, -1, -1), v.expand(batch, -1, -1, -1)),
              (ck.expand(batch, -1, -1, -1), cv.expand(batch, -1, -1, -1))) for (k, v), (ck, cv) in cache],
        )

    def forward_static(
        self,
        input_tokens: torch.Tensor,
        input_num: torch.Tensor | None,
        memory: torch.Tensor,
        static_cache: StaticKVCache,
        positions: torch.Tensor,
        live: int,
    ) -> torch.Tensor:
        """Static-shape single-token decode step, each row at its own position. Mirrors ``forward`` (numeric
        embedding routing identical) but the decoder writes K/V into ``static_cache`` at ``positions`` (one
        absolute slot per row) and self-attention reads the slots [0, ``live``) under a per-row causal mask,
        instead of the dynamic cat-grow path. Returns logits only (the cache is mutated in place). See
        static_kv.py."""
        self.memory = memory
        if input_num is not None:
            input_num_pre_encodings = self.pre_encoder_numeric_tokens(input_num)
            numeric_embeddings = self.numeric_embedding(input_num_pre_encodings)
            if numeric_embeddings.dim() == 4 and numeric_embeddings.size(-2) == 1:
                numeric_embeddings = numeric_embeddings.squeeze(-2)
            # See forward(): zero the embedding OUTPUT at NaN (no-number) positions.
            payload_mask = ~torch.isnan(input_num)
            if payload_mask.dim() == numeric_embeddings.dim():
                numeric_embeddings = numeric_embeddings * payload_mask
            else:
                numeric_embeddings = numeric_embeddings * payload_mask.unsqueeze(-1)
        else:
            numeric_embeddings = None

        decoder_output = self.decoder.forward_static(input_tokens, self.memory, numeric_embeddings, static_cache, positions, live)
        return self._logits(decoder_output)

    def complexity_prefix(self, mu: "float | int | None" = None, *,
                          sigma: "float | None" = None,
                          bounds: "tuple[float, float] | None" = None,
                          **removed: Any) -> tuple[list[int], list[float]]:
        """The generation prompt, up to the point where the model takes over::

            <bos> <complexity> <float> </complexity> <expression>

        The harness opens ``<expression>`` and the model writes only the body; generation starts at the
        LAST token here.

        ``mu`` conditions on a stated complexity: it rides the numeric channel of a compact
        ``<float>``, because a number the CALLER supplies is compact. Sweep it over a grid
        for an accuracy-complexity front from one model. ``mu`` is simplipy's integer
        measure of the MASKED target (``engine.complexity``), exactly as trained.

        ``sigma`` adds a spread to the stated ``mu`` (both in mu units) for a model trained with
        ``complexity_block.spread``: the block then carries two ``<float>`` tokens, mean then spread.
        ``bounds=(low, high)`` states a complexity range instead.

        Returns ``(initial_tokens, input_num)`` for generation.
        """
        refuse_removed(removed, REMOVED_PROMPT_KEYS, where="complexity_prefix")
        unknown = sorted(set(removed) - set(REMOVED_PROMPT_KEYS))
        if unknown:
            raise TypeError(f"complexity_prefix got unexpected keyword arguments {unknown}")
        if sigma is not None and mu is None:
            raise ValueError("sigma is the spread of a stated complexity: give mu as well")
        if bounds is not None and (mu is not None or sigma is not None):
            raise ValueError("bounds=(low, high) states a complexity range on its own: drop mu and sigma")
        if mu is None and bounds is None:
            raise ValueError("give mu=<value> (a stated complexity) or bounds=(low, high) (a stated range)")
        # Deferred import: flash_ansr.data imports the model package, not the other way around.
        from flash_ansr.data.serialization import (
            COMPACT_CONSTANT_TOKEN, COMPLEXITY_END_TOKEN, COMPLEXITY_RANGE_TOKEN, COMPLEXITY_START_TOKEN)

        required: list[str] = []
        if mu is not None:
            required += [COMPLEXITY_START_TOKEN, COMPACT_CONSTANT_TOKEN, COMPLEXITY_END_TOKEN]
        if bounds is not None:
            required += [COMPLEXITY_START_TOKEN, COMPLEXITY_RANGE_TOKEN, COMPACT_CONSTANT_TOKEN, COMPLEXITY_END_TOKEN]
        missing = [token for token in required if token not in self.tokenizer]
        if missing:
            raise ValueError(f"this checkpoint's vocabulary is missing {missing}")

        tokens = [self.tokenizer['<bos>']]
        numeric = [float("nan")]
        if mu is not None:
            if sigma is None:
                tokens += [self.tokenizer[COMPLEXITY_START_TOKEN],
                           self.tokenizer[COMPACT_CONSTANT_TOKEN],
                           self.tokenizer[COMPLEXITY_END_TOKEN]]
                numeric += [float("nan"), float(mu), float("nan")]
            else:
                tokens += [self.tokenizer[COMPLEXITY_START_TOKEN],
                           self.tokenizer[COMPACT_CONSTANT_TOKEN],
                           self.tokenizer[COMPACT_CONSTANT_TOKEN],
                           self.tokenizer[COMPLEXITY_END_TOKEN]]
                numeric += [float("nan"), float(mu), float(sigma), float("nan")]
        if bounds is not None:
            low, high = (float(value) for value in bounds)
            if not low <= high:
                raise ValueError(f"bounds must satisfy low <= high, got {bounds!r}")
            tokens += [self.tokenizer[COMPLEXITY_START_TOKEN], self.tokenizer[COMPLEXITY_RANGE_TOKEN],
                       self.tokenizer[COMPACT_CONSTANT_TOKEN], self.tokenizer[COMPACT_CONSTANT_TOKEN],
                       self.tokenizer[COMPLEXITY_END_TOKEN]]
            numeric += [float("nan"), float("nan"), low, high, float("nan")]
        if '<expression>' in self.tokenizer:
            # Generation starts after <expression> and the model writes the body only. Force-feeding a
            # token it would have emitted anyway removes a step where it could emit something else.
            tokens.append(self.tokenizer['<expression>'])
            numeric.append(float("nan"))
        return tokens, numeric

    def _resolve_generation_prefix(
        self,
        *,
        prompt_prefix: PromptPrefix | None,
        initial_tokens: list[int] | None = None,
        input_num: list[float] | None = None,
    ) -> tuple[list[int], list[float] | None]:
        if prompt_prefix is not None:
            tokens = [int(token) for token in prompt_prefix.tokens]
            numeric_values = [float(value) for value in prompt_prefix.numeric]
            return tokens, numeric_values

        if initial_tokens is not None:
            tokens = list(initial_tokens)
            numeric = [float(value) for value in input_num] if input_num is not None else None
            return tokens, numeric

        if self.preprocessor is None:
            return [self.tokenizer['<bos>']], None

        serialized = self.preprocessor.serialize_prompt_prefix()

        tokens = [int(token) for token in serialized['input_ids']]
        numeric_values = [float(value) for value in serialized['input_num']]

        return tokens, numeric_values

    def sample_top_kp(
        self,
        data: torch.Tensor,
        draws: int = 10,
        top_k: int = 0,
        top_p: float = 1,
        max_len: int = 100,
        batch_size: int = 128,
        temperature: float = 1.0,
        valid_only: bool = True,
        simplify: bool = True,
        unique: bool = True,
        verbose: bool = False,
        use_cache: bool = False,
        return_raw: bool = False,
        static_decode: bool | None = None,
        *,
        prompt_prefix: PromptPrefix | None = None,
        initial_tokens: list[int] | None = None,
        input_num: list[float] | None = None,
        memory: torch.Tensor | None = None,
        guidance_weight: float | None = None,
    ) -> tuple[list[list[int]], list[float], list[bool]] | tuple[list[list[int]], list[float]]:
        """Decode candidate expressions from ``data`` by top-k / top-p (nucleus) sampling.

        Draws ``draws`` samples per problem, optionally routing through the static-shape decode
        path and classifier-free guidance. Post-processing extracts, simplifies, deduplicates and
        sorts the sampled sequences unless ``return_raw`` short-circuits it.

        Parameters
        ----------
        data : torch.Tensor
            The encoded ``(X, y)`` support set conditioning the decoder.
        draws : int, optional
            Number of independent samples to draw per problem. Defaults to 10.
        top_k : int, optional
            Restrict sampling to the ``top_k`` most likely tokens (0 disables). Defaults to 0.
        top_p : float, optional
            Nucleus threshold: sample from the smallest set of tokens whose cumulative
            probability exceeds ``top_p``. Defaults to 1.
        max_len : int, optional
            Maximum decoded sequence length. Defaults to 100.
        batch_size : int, optional
            Number of samples decoded per forward pass. Defaults to 128.
        temperature : float, optional
            Softmax temperature applied to the logits before sampling. Defaults to 1.0.
        valid_only : bool, optional
            Keep only grammar-valid completed sequences. Defaults to True.
        simplify : bool, optional
            Canonicalize decoded expressions with SimpliPy during post-processing. Defaults to
            True. Two-state only: the ``'sympy'`` selector was removed (see
            :func:`flash_ansr.utils.generation.validate_simplify`).
        unique : bool, optional
            Deduplicate by constantified skeleton. Defaults to True.
        verbose : bool, optional
            Show a progress bar over decoding steps. Defaults to False.
        use_cache : bool, optional
            Reuse decoder key/value caches across steps. Defaults to False.
        return_raw : bool, optional
            Return the raw ``(sequences, scores)`` before post-processing. Defaults to False.
        static_decode : bool or None, optional
            Tri-state selector for the static-shape decode path. ``None`` uses the deployed
            default for capable models; ``True``/``False`` force it on/off (an unsupported
            ``True`` warns and falls back to dynamic). Defaults to ``None``.
        prompt_prefix : PromptPrefix, optional
            Prompt prefix prepended before decoding.
        initial_tokens : list[int], optional
            Explicit initial token prefix to start decoding from.
        input_num : list[float], optional
            Numeric values aligned with ``initial_tokens`` for the numeric embedding.
        memory : torch.Tensor, optional
            Precomputed encoder memory, bypassing re-encoding of ``data``.
        guidance_weight : float, optional
            Classifier-free guidance weight (optional-condition models only): ``1`` is a pure
            conditioned decode, ``0`` a pure prior decode, ``>1`` amplifies the data signal.

        Returns
        -------
        tuple
            When ``return_raw`` is False, ``(sequences, scores, is_valid)`` after
            post-processing; when ``return_raw`` is True, the raw ``(sequences, scores)``.
        """
        # Refuse a removed simplifier BEFORE decoding: `return_raw=True` skips post-processing
        # entirely, so a guard only in `_postprocess_sampled` would let the request through.
        simplify = validate_simplify(simplify)

        # Static-shape, position-indexed-KV decode: route to the row-refill static loop.
        # `static_decode` is tri-state: None -> the deployed default for capable models, True/False explicit
        # (resolved + capability-gated by `_resolve_static_decode`; unsupported True -> warn + dynamic).
        # Direct callers needing the dynamic path's activation hooks (recorder/interventions) pass False.
        # The dynamic path below is byte-unchanged when the resolved value is False.
        static_decode = self._resolve_static_decode(static_decode)

        # Classifier-free guidance. The guidance weight w combines the
        # conditioned next-token logits (real (X, y) encoder memory) with the unconditioned logits (the
        # learned `null_memory`):  guided = uncond + w * (cond - uncond).
        #   w == 1 -> pure conditioned decode (byte-identical to the plain path; the cond fast-path);
        #   w == 0 -> pure unconditional / prior decode (substitute null_memory; the null fast-path);
        #   w  > 1 -> amplify the data signal; 0 < w < 1 -> interpolate toward the prior.
        # The general (w not in {0, 1}) path runs a SECOND forward per step and is not KV-cache / static
        # compatible yet, so it forces the dynamic, cache-free loop. The w in {0, 1} fast-paths keep the
        # static / cache path and give the exact correctness floors.
        guided = False
        uncond_memory: torch.Tensor | None = None
        if guidance_weight is not None:
            guidance_weight = float(guidance_weight)
            # `.detach()` is load-bearing: `null_memory` is an nn.Parameter and `.to()` returns it
            # unchanged when already on the target device, so assigning it to `self.memory` inside
            # `forward` would register 'memory' as a Parameter and poison the next plain-tensor forward.
            if guidance_weight == 0.0:
                # Pure unconditional / prior decode: substitute the learned null_memory, decode plainly.
                memory = self.null_memory.detach().to(device=data.device)
            elif guidance_weight == 1.0:
                pass  # Pure conditioned decode == the plain path; nothing to substitute.
            else:
                guided = True
                static_decode = False  # the two-forward combine is dynamic + cache-free
                use_cache = False
                uncond_memory = self.null_memory.detach().to(device=data.device)

        if static_decode:
            return self._sample_top_kp_static(
                data, draws=draws, top_k=top_k, top_p=top_p, max_len=max_len,
                batch_size=batch_size, temperature=temperature, valid_only=valid_only,
                simplify=simplify, unique=unique, verbose=verbose, return_raw=return_raw,
                prompt_prefix=prompt_prefix, initial_tokens=initial_tokens,
                input_num=input_num, memory=memory)

        device = data.device

        # --- 1. Vectorized Initialization ---
        base_tokens, base_input_num = self._resolve_generation_prefix(
            prompt_prefix=prompt_prefix,
            initial_tokens=initial_tokens,
            input_num=input_num,
        )

        prefix_length = len(base_tokens)
        if prefix_length > max_len:
            raise ValueError(f"Initial token prefix length ({prefix_length}) exceeds max_len ({max_len}).")

        # Pre-allocate tensors on the target device
        sequences = torch.full((draws, max_len), self.tokenizer['<pad>'], device=device, dtype=torch.long)
        if prefix_length > 0:
            prefix_tensor = torch.tensor(base_tokens, device=device, dtype=torch.long)
            sequences[:, :prefix_length] = prefix_tensor

        scores = torch.zeros(draws, device=device, dtype=torch.float)
        is_finished = torch.zeros(draws, device=device, dtype=torch.bool)

        eos_token = self.tokenizer['<eos>']
        if prefix_length > 0 and base_tokens[-1] == eos_token:
            is_finished[:] = True

        if memory is None:
            memory = self._create_memory(data)

        # Pre-allocate the numeric template once
        numeric_template: torch.Tensor | None = None
        if base_input_num is not None:
            numeric_template = torch.full((max_len,), float('nan'), device=device, dtype=NUMERIC_DTYPE)
            numeric_template[:len(base_input_num)] = torch.tensor(base_input_num, device=device, dtype=NUMERIC_DTYPE)

        def build_input_num_tensor(current_length: int, batch_size: int) -> torch.Tensor | None:
            if numeric_template is None:
                return None
            return numeric_template[:current_length].unsqueeze(0).expand(batch_size, -1).unsqueeze(-1)

        # --- 2. Vectorized Generation Loop with Mini-batching ---
        # KV-cache state: list of per-layer caches, each holding tensors of shape
        # (draws, n_heads, cached_len, head_dim).  Indexed by batch_indices per mini-batch.
        kv_cache: list | None = None

        with torch.no_grad():
            total_steps = max(0, max_len - prefix_length)
            pbar = tqdm(total=total_steps, disable=not verbose, desc="Generating tokens", smoothing=0.0)
            for current_length in range(prefix_length, max_len):
                if is_finished.all():
                    break

                active_indices = (~is_finished).nonzero(as_tuple=True)[0]
                if active_indices.numel() == 0:
                    break

                step_kv_parts: list[tuple[torch.Tensor, list]] = []
                # The cached path's first step is the prefill of the shared token prefix: one row's worth
                # of work, broadcast over every mini-batch (see _shared_prefill).
                shared: tuple[torch.Tensor, list] | None = None
                if use_cache and kv_cache is None and memory.shape[0] == 1 and not guided:
                    shared = self._shared_prefill(
                        sequences[:2, :current_length] if draws > 1 else sequences[:1, :current_length],
                        build_input_num_tensor(current_length, min(2, draws)), memory)

                for start_idx in range(0, len(active_indices), batch_size):
                    batch_indices = active_indices[start_idx: start_idx + batch_size]

                    if use_cache and kv_cache is not None:
                        # Incremental: only feed the last token
                        input_ids_tensor = sequences[batch_indices, current_length - 1: current_length]
                        # Pass numeric embedding for the new token position to preserve bias contribution
                        if numeric_template is not None:
                            input_num_tensor = numeric_template[current_length - 1:current_length].unsqueeze(0).expand(len(batch_indices), -1).unsqueeze(-1)
                        else:
                            input_num_tensor = None
                        batch_past = [
                            (
                                (layer_cache[0][0][batch_indices], layer_cache[0][1][batch_indices]),
                                (layer_cache[1][0][batch_indices], layer_cache[1][1][batch_indices]),
                            )
                            for layer_cache in kv_cache
                        ]
                    else:
                        input_ids_tensor = sequences[batch_indices, :current_length]
                        input_num_tensor = build_input_num_tensor(current_length, len(batch_indices))
                        batch_past = None

                    if shared is not None and batch_past is None:
                        result = self._expand_prefill(shared[0], shared[1], len(batch_indices))
                    else:
                        result = self.forward(input_ids_tensor, None, input_num=input_num_tensor, memory=memory, past_key_values=batch_past, use_cache=use_cache)

                    if use_cache:
                        logits, new_past = result
                        step_kv_parts.append((batch_indices, new_past))
                    else:
                        logits = result

                    next_token_logits = logits[:, -1, :]

                    # Recorded candidate score = the CONDITIONED model log-likelihood, captured BEFORE
                    # guidance / top_k / temperature / top_p. The sampler invariant is that `original_scores`
                    # excludes every sampling-shaping transform; CFG is one such transform (it steers WHICH
                    # tokens are drawn), so it must not contaminate the persisted log-prob that feeds candidate
                    # ranking + the save-all-raw pipeline -- and for w > 1 the guided logits are not a
                    # normalized likelihood anyway.
                    original_scores = torch.log_softmax(next_token_logits, dim=-1)

                    if guided:
                        # Second (unconditional) forward on the SAME partial sequences, with null_memory,
                        # combined BEFORE the top_k/top_p/temperature shaping. use_cache is False here, so
                        # both forwards recompute the full prefix and stay aligned step-for-step. This shapes
                        # only the SAMPLING distribution; `original_scores` above stays the conditioned score.
                        logits_uncond = self.forward(input_ids_tensor, None, input_num=input_num_tensor, memory=uncond_memory, use_cache=False)
                        assert isinstance(logits_uncond, torch.Tensor)  # use_cache=False -> Tensor (narrow the union for mypy)
                        next_token_uncond = logits_uncond[:, -1, :]
                        next_token_logits = next_token_uncond + guidance_weight * (next_token_logits - next_token_uncond)

                    next_token_logits = shape_logits(next_token_logits, top_k, top_p, temperature)
                    probs = torch.softmax(next_token_logits, dim=-1)
                    sampled_tokens = torch.multinomial(probs, num_samples=1).squeeze(-1)

                    sequences[batch_indices, current_length] = sampled_tokens
                    scores[batch_indices] += torch.gather(original_scores, 1, sampled_tokens.unsqueeze(-1)).squeeze(-1)
                    is_finished[batch_indices] |= (sampled_tokens == eos_token)

                # Assemble updated KV-cache from mini-batch parts
                if use_cache and step_kv_parts:
                    n_layers = len(step_kv_parts[0][1])
                    new_kv_cache = []
                    for li in range(n_layers):
                        if kv_cache is None:
                            # Prefill: concatenate all parts in sample order
                            sa_k = torch.cat([p[1][li][0][0] for p in step_kv_parts], dim=0)
                            sa_v = torch.cat([p[1][li][0][1] for p in step_kv_parts], dim=0)
                            ca_k = torch.cat([p[1][li][1][0] for p in step_kv_parts], dim=0)
                            ca_v = torch.cat([p[1][li][1][1] for p in step_kv_parts], dim=0)
                        else:
                            # Incremental: self-attn cache grows by 1 token, cross-attn is static
                            old_sa_k, old_sa_v = kv_cache[li][0]
                            ca_k, ca_v = kv_cache[li][1]
                            # Pad self-attention cache by 1 position for all samples
                            pad_shape = (old_sa_k.shape[0], old_sa_k.shape[1], 1, old_sa_k.shape[3])
                            sa_k = torch.cat([old_sa_k, old_sa_k.new_zeros(pad_shape)], dim=2)
                            sa_v = torch.cat([old_sa_v, old_sa_v.new_zeros(pad_shape)], dim=2)
                            # Scatter active results into the padded cache
                            for batch_idx, new_past in step_kv_parts:
                                sa_k[batch_idx] = new_past[li][0][0]
                                sa_v[batch_idx] = new_past[li][0][1]
                        new_kv_cache.append(((sa_k, sa_v), (ca_k, ca_v)))
                    kv_cache = new_kv_cache

                pbar.update(1)
            pbar.close()

        completed_sequences = sequences.cpu().tolist()
        completed_scores = scores.cpu().tolist()

        if return_raw:
            # Raw exit: the GPU sampling output BEFORE post-processing (extract/simplify/dedup/sort).
            # FlashANSR.generate's chunked path uses this to run ONE parallel simplify pass over all
            # chunks' candidates, then calls _postprocess_sampled with a precomputed simplify_map.
            return completed_sequences, completed_scores

        return self._postprocess_sampled(
            completed_sequences, completed_scores,
            simplify=simplify, unique=unique, valid_only=valid_only,
            eos_token=eos_token, verbose=verbose,
        )

    def _sample_top_kp_static(
        self,
        data: torch.Tensor,
        draws: int = 10,
        top_k: int = 0,
        top_p: float = 1,
        max_len: int = 100,
        batch_size: int = 128,
        temperature: float = 1.0,
        valid_only: bool = True,
        simplify: bool = True,
        unique: bool = True,
        verbose: bool = False,
        return_raw: bool = False,
        check_every: int = 8,
        *,
        prompt_prefix: PromptPrefix | None = None,
        initial_tokens: list[int] | None = None,
        input_num: list[float] | None = None,
        memory: torch.Tensor | None = None,
    ) -> tuple[list[list[int]], list[float], list[bool]] | tuple[list[list[int]], list[float]]:
        """Static-shape, position-indexed-KV variant of ``sample_top_kp``: a row-refill decode.

        A fixed set of ``min(batch_size, draws)`` rows works through a queue of ``draws`` draws. Each row holds
        one draw at a time, at its own position. When a draw ends (``<eos>``, or ``max_len`` reached), its row
        takes the next draw from the queue and starts again after the prompt prefix. So the decode takes about
        (sum of the draw lengths) / rows steps, instead of running each chunk of rows until its longest draw
        ends. Every step is one ``forward_static`` of a fixed number of rows: each row writes its new K/V in
        place at its own position (no ``torch.cat`` grow, no active-row gather), and self-attention reads only
        the slots up to the furthest row's position.

        The host looks at the rows once every ``check_every`` steps (one device sync): it collects the draws
        that ended and refills their rows. In between, a row whose draw has ended writes nothing and adds
        nothing to its score, so the output equals a loop that stopped the draw at its ``<eos>``. Once the
        queue is empty, a check may move the rows still holding a draw to the front and step only those (at
        least halving the rows each time; see ``_decode_refill``). On CUDA each step shape is recorded once as
        a CUDA graph and replayed; the tokens are the same as without graphs.

        Each token is drawn by the Gumbel-max race, argmax(shaped logits + Gumbel noise), from the logits
        shaped by top-k, temperature and top-p exactly as the dynamic path shapes them. That is the same
        categorical distribution ``torch.multinomial`` draws from, without a host sync. The score is the RAW
        log-softmax of the sampled token, before any shaping, as in the dynamic path.

        Draws are i.i.d.: the draw at output index i follows the same distribution as the dynamic path's, but
        under the same seed it is a different draw, because the random stream and the order in which draws end
        differ. Greedy decoding (``top_k=1``) gives the same tokens.

        ``memory`` of batch 1 is shared by every draw (one prefill serves every row); a ``memory`` of batch
        ``draws`` gives each draw its own (a prefill per refill). Deployed decoder configuration only: pre-norm,
        RoPE on self-attention (``supports_static_decode``).
        """
        simplify = validate_simplify(simplify)
        global STATIC_DECODE_CALL_COUNT
        STATIC_DECODE_CALL_COUNT += 1  # engagement proof for gates (see module-level definition)
        device = data.device

        # The dynamic path gets this for free: RotaryEmbedding.forward refuses seq_len >
        # max_seq_len with a ValueError naming both numbers. The static path indexes the RoPE
        # table directly, so an over-long max_len reaches the GPU as an out-of-bounds gather --
        # a device-side assert, which POISONS the CUDA context for the whole process rather
        # than raising something a caller can act on. Checked once here, not per step: reading
        # a position tensor's max() inside the loop would sync the device every token.
        rope_limit = int(self.decoder_max_seq_len)   # counts tokens; the decoder's RoPE table adds the prefix itself
        if max_len > rope_limit:
            raise ValueError(
                f"max_len {max_len} exceeds the decoder's max_seq_len {rope_limit}; the static "
                f"decode indexes the RoPE table by absolute position and cannot extrapolate.")

        base_tokens, base_input_num = self._resolve_generation_prefix(
            prompt_prefix=prompt_prefix, initial_tokens=initial_tokens, input_num=input_num)
        prefix_length = len(base_tokens)
        if prefix_length > max_len:
            raise ValueError(f"Initial token prefix length ({prefix_length}) exceeds max_len ({max_len}).")
        if prefix_length == 0:
            raise ValueError("static decode requires a non-empty prefix (dynamic prefill seeds the cache).")

        # The output lives on the host: the check that finds a draw ended copies it out.
        sequences = torch.full((draws, max_len), self.tokenizer['<pad>'], dtype=torch.long)
        sequences[:, :prefix_length] = torch.tensor(base_tokens, dtype=torch.long)
        scores = torch.zeros(draws, dtype=torch.float)

        eos_token = self.tokenizer['<eos>']

        if memory is None:
            memory = self._create_memory(data)
        if memory.shape[0] not in (1, draws):
            raise ValueError(f"memory batch dim {memory.shape[0]} must be 1 (broadcast) or draws ({draws}).")

        numeric_template: torch.Tensor | None = None
        if base_input_num is not None:
            numeric_template = torch.full((max_len,), float('nan'), device=device, dtype=NUMERIC_DTYPE)
            numeric_template[:len(base_input_num)] = torch.tensor(base_input_num, device=device, dtype=NUMERIC_DTYPE)

        # Nothing to sample when the prefix already ends every draw (<eos>) or fills max_len.
        if draws > 0 and base_tokens[-1] != eos_token and prefix_length < max_len:
            with torch.no_grad():
                self._decode_refill(
                    sequences, scores, memory, numeric_template, prefix_length, max_len=max_len,
                    rows=min(int(batch_size), draws), top_k=top_k, top_p=top_p, temperature=temperature,
                    check_every=check_every, verbose=verbose)

        completed_sequences = sequences.tolist()
        completed_scores = scores.tolist()

        if return_raw:
            return completed_sequences, completed_scores

        return self._postprocess_sampled(
            completed_sequences, completed_scores,
            simplify=simplify, unique=unique, valid_only=valid_only,
            eos_token=eos_token, verbose=verbose,
        )

    def _decode_refill(
        self,
        sequences: torch.Tensor,
        scores: torch.Tensor,
        memory: torch.Tensor,
        numeric_template: torch.Tensor | None,
        prefix_length: int,
        *,
        max_len: int,
        rows: int,
        top_k: int,
        top_p: float,
        temperature: float,
        check_every: int,
        verbose: bool,
    ) -> None:
        """The row-refill loop of :meth:`_sample_top_kp_static`. Fills the host tensors ``sequences``
        ``(draws, max_len)`` (the prompt prefix already written) and ``scores`` ``(draws,)`` in place.

        A step covers the leading ``width`` rows: all ``rows`` while the queue still holds draws. Once it is
        empty, rows whose draw has ended have nothing left to do; when the rows still holding a draw fit in a
        power of two of rows below the width (at least ``_TAIL_MIN_ROWS``), a host check moves them to the front
        and the steps cover only those rows. Each such move at least halves the width, so there are at most
        log2(rows / _TAIL_MIN_ROWS) + 1 of them, and together they copy at most the cache's own size.

        On CUDA the step is a graph: :class:`StepGraphs` captures each step shape (width, slots read) the second
        time it comes up and replays it from then on. Elsewhere the step runs eagerly. Both run the same
        ``decode_step``, which samples, records and feeds every row's token in place in the buffers below."""
        device = memory.device
        draws = sequences.shape[0]
        eos_token = self.tokenizer['<eos>']
        pad_token = self.tokenizer['<pad>']
        per_draw = memory.shape[0] > 1      # one encoder memory per draw (batch == draws); else one for all
        block0 = self.decoder.layers[0]
        n_heads = block0.self_attention.n_heads
        head_dim = block0.self_attention.head_dim
        n_layers = len(self.decoder.layers)

        prefix_ids = sequences[:1, :prefix_length].to(device)
        prefix_num = None if numeric_template is None else numeric_template[:prefix_length].view(1, -1, 1)

        def prefill(draw_ids: torch.Tensor) -> tuple[torch.Tensor, list]:
            """The next-token logits after the prefix and the prefix's K/V: for the draws' own memories, or (batch
            1) for the one memory every draw shares."""
            mem = memory[draw_ids] if per_draw else memory
            n = mem.shape[0]
            logits, past = self.forward(
                prefix_ids.expand(n, -1), None, memory=mem, use_cache=True,
                input_num=None if prefix_num is None else prefix_num.expand(n, -1, -1))
            return logits[:, -1, :], past

        first_logits, first_past = prefill(torch.arange(rows, device=device))
        kv_dtype = first_past[0][0][0].dtype   # the K/V's own dtype (bf16 under autocast), not the fp32 head's

        # Runtime VRAM spill-guard (WSL2/unified memory has NO clean OOM: an over-budget batch spills to
        # system RAM and runs ~28x slower -- measured). The auto row count is picked conservatively, so this is
        # a BACKSTOP for an explicit oversized batch_size. Pre-flight here; after the first `check_every` steps
        # (once the step's transients exist), if this decode's live working set climbs past
        # _VRAM_GUARD_FRACTION of what was available, raise loudly rather than crawl. Use max_memory_ALLOCATED
        # (live tensors), NOT reserved: the caching-allocator RESERVED pool is a process-global high-water that
        # a PRIOR run (e.g. a wide dynamic decode) can leave inflated and never release, which would false-trip
        # the guard on an innocent later static call. Reset the allocated peak so it reflects THIS decode.
        guard: tuple[float, int] | None = None
        if device.type == 'cuda':
            try:
                # Budget = what this process can still allocate without spilling = physical FREE + its own
                # REUSABLE held pool (reserved - allocated). Using free alone would under-budget on a card
                # whose allocator pool already grew; using total would over-budget on a SHARED card.
                free0 = torch.cuda.mem_get_info(device)[0]
                alloc0 = torch.cuda.memory_allocated(device)
                avail = free0 + (torch.cuda.memory_reserved(device) - alloc0)
                # Pre-flight: reject a grossly oversized row count BEFORE allocating the cache. Per row: the
                # cache's own slots (max_len self-attention K/V, plus the cross-attention K/V of a per-draw
                # memory) in the K/V's dtype, padded by _GUARD_OVERHEAD (LARGER than the cap's 1.6 -> an
                # independent backstop) for the step's transients.
                slots = max_len + (memory.shape[1] if per_draw else 0)
                per_row = 2 * n_layers * n_heads * head_dim * slots * first_past[0][0][0].element_size() * _GUARD_OVERHEAD
                if rows * per_row > _VRAM_GUARD_FRACTION * avail:
                    raise RuntimeError(
                        f"static decode batch={rows} projected {rows * per_row / 1024**3:.1f} GB > "
                        f"{_VRAM_GUARD_FRACTION:.0%} of {avail / 1024**3:.1f} GB available VRAM; reduce "
                        f"batch_size or set static_decode=False (WSL2 would spill to system RAM, ~28x slower).")
                torch.cuda.reset_peak_memory_stats(device)
                guard = (avail, alloc0)
            except RuntimeError:
                raise
            except Exception:
                guard = None

        cache = StaticKVCache(
            n_layers=n_layers, batch=rows, n_heads=n_heads, head_dim=head_dim, max_len=max_len, device=device,
            dtype=kv_dtype, cross_per_row=per_draw)
        # Every row takes its first draw now: draws [0, rows). A row only ever writes at slots >= prefix_length,
        # so with one shared memory the prefix K/V seeded here serve every later draw of the row as well.
        all_rows = torch.arange(rows, device=device)
        cache.seed_rows(all_rows, first_past)
        del first_past
        shared_logits = None if per_draw else first_logits

        # Device state, one entry per row, in buffers that stay put for the whole call (a step graph reads and
        # writes them in place). Column max_len of `row_tokens` takes the writes of rows whose draw has ended, so
        # they never touch a token.
        next_logits = first_logits.expand(rows, -1).clone()
        row_tokens = torch.full((rows, max_len + 1), pad_token, dtype=torch.long, device=device)
        row_tokens[:, :prefix_length] = prefix_ids
        position = torch.full((rows,), prefix_length, dtype=torch.long, device=device)  # slot of the next token
        row_score = torch.zeros(rows, dtype=torch.float, device=device)
        ended = torch.zeros(rows, dtype=torch.bool, device=device)     # the row's draw has ended

        # The numeric channel past the prefix is NaN (no number) unless the caller's input_num runs past its tokens.
        # A NaN position adds an exactly-zero numeric embedding (forward_static zeroes it), so then it is skipped.
        step_numeric = numeric_template
        if numeric_template is not None and bool(torch.isnan(numeric_template[prefix_length:]).all()):
            step_numeric = None

        def decode_step(width: int, live_slots: int) -> None:
            """One step of the leading `width` rows: sample each row's next token from `next_logits`, record it and
            its RAW (pre-shaping) log-probability, and feed it, which writes the next logits back into
            `next_logits`. Self-attention reads the slots [0, live_slots). Device work only: no host sync."""
            logits = next_logits[:width]
            pos = position[:width]
            done = ended[:width]
            original_scores = torch.log_softmax(logits, dim=-1)
            work = shape_logits(logits, top_k, top_p, temperature)
            # Gumbel-max: argmax_j (work_j + G_j), G_j = -log(-log U_j), U_j ~ U[0, 1) i.i.d., is token j with
            # probability softmax(work)_j. U = 0 gives G = -inf, which never wins, so a masked token (-inf) cannot.
            sampled = (work - torch.rand_like(work).log_().neg_().log_()).argmax(dim=-1)

            live = ~done
            sampled = torch.where(live, sampled, pad_token)
            row_tokens[:width].scatter_(1, torch.where(live, pos, max_len).unsqueeze(1), sampled.unsqueeze(1))
            row_score[:width] += torch.where(live, original_scores.gather(1, sampled.unsqueeze(1)).squeeze(1), 0.0)
            done |= (sampled == eos_token) | (pos == max_len - 1)

            # Feed every row's token at its slot. A row whose draw has ended computes a step nobody reads; its slot
            # stays below max_len.
            step_position = pos.clamp(max=max_len - 1)
            logits_full = self.forward_static(
                sampled.unsqueeze(1), None if step_numeric is None else step_numeric[step_position].view(-1, 1, 1),
                memory, cache, step_position, live_slots)
            logits.copy_(logits_full[:, -1, :])
            pos += live

        run_step = StepGraphs(decode_step) if device.type == 'cuda' else decode_step

        # Host state: the draw each row holds (-1: none) and the step at which it took it.
        row_draw = np.arange(rows)
        row_start = np.zeros(rows, dtype=np.int64)
        next_draw = rows
        width = rows

        pbar = tqdm(total=draws, disable=not verbose, desc="Generating tokens (static)", smoothing=0.0)
        step = 0
        live_from = 0
        while True:
            if step % check_every == 0:
                ended_host = ended[:width].cpu().numpy()   # the one device sync of a check
                finished = np.flatnonzero(ended_host & (row_draw[:width] >= 0))
                if finished.size:
                    finished_rows = torch.from_numpy(finished).to(device)
                    finished_draws = torch.from_numpy(row_draw[finished])
                    sequences[finished_draws] = row_tokens[finished_rows, :max_len].cpu()
                    scores[finished_draws] = row_score[finished_rows].cpu()
                    row_draw[finished] = -1
                    pbar.update(finished.size)
                free = np.flatnonzero(ended_host)[:draws - next_draw]
                if free.size:
                    refill = torch.from_numpy(free).to(device)
                    if per_draw:
                        new_logits, new_past = prefill(torch.arange(next_draw, next_draw + free.size, device=device))
                        cache.seed_rows(refill, new_past)
                    else:
                        new_logits = shared_logits
                    next_logits[refill] = new_logits
                    row_tokens[refill, prefix_length:] = pad_token
                    position[refill] = prefix_length
                    row_score[refill] = 0.0
                    ended[refill] = False
                    row_draw[free] = np.arange(next_draw, next_draw + free.size)
                    row_start[free] = step
                    next_draw += free.size
                holding = np.flatnonzero(row_draw[:width] >= 0)
                if not holding.size:
                    break
                # A row that took its draw at step s is at slot prefix_length + (step - s) at this step, or has
                # ended: the earliest start bounds every live row's position until the next check.
                live_from = int(row_start[holding].min())
                narrow = max(_TAIL_MIN_ROWS, 1 << (holding.size - 1).bit_length())
                if next_draw == draws and narrow < width:
                    # The queue is empty, so no row takes a draw again: move the rows still holding one to the front
                    # (their K/V up to the furthest slot written, their tokens, positions, scores and next logits)
                    # and step only the leading `narrow` rows. The rows after them hold no draw; marking them ended
                    # keeps `ended` true of every row without one (else a stale copy of a moved row decodes on).
                    keep = torch.from_numpy(holding).to(device)
                    cache.compact(keep, slots=min(max_len, prefix_length + step - live_from))
                    for buf in (next_logits, row_tokens, position, row_score, ended):
                        buf[:holding.size] = buf[keep]
                    ended[holding.size:narrow] = True
                    row_draw[:holding.size] = row_draw[holding]
                    row_draw[holding.size:] = -1
                    row_start[:holding.size] = row_start[holding]
                    width = narrow
                if guard is not None and step == check_every:
                    # spill-guard backstop: fail loud if this decode's ADDED working set (peak allocated DELTA over
                    # the decode-start baseline -- the part that grew the pool) is over budget. Delta vs available,
                    # both ALLOCATED-based (not the process-global reserved pool, which a prior wide run can leave
                    # inflated -> false-fire).
                    added = torch.cuda.max_memory_allocated(device) - guard[1]
                    if added > _VRAM_GUARD_FRACTION * guard[0]:
                        raise RuntimeError(
                            f"static decode batch={rows} added {added / 1024**3:.1f} GB > "
                            f"{_VRAM_GUARD_FRACTION:.0%} of {guard[0] / 1024**3:.1f} GB available VRAM; on "
                            f"WSL2/unified memory this spills to system RAM (~28x slower) instead of OOM. "
                            f"Pass a smaller batch_size or static_decode=False.")

            # Self-attention reads the slots up to the furthest row's position, rounded up to a multiple of
            # _LIVE_SLOT_BUCKET slots -- of more at fewer than _LIVE_BUCKET_ROWS rows, where extra slots cost little
            # and fewer step shapes mean fewer graphs to capture.
            bucket = _LIVE_SLOT_BUCKET * max(1, _LIVE_BUCKET_ROWS // width)
            live_slots = min(max_len, -(-(prefix_length + step - live_from + 1) // bucket) * bucket)
            run_step(width, live_slots)
            step += 1
        pbar.close()

    def _realize_emission(self, encoded_expression: list[int]) -> list[str] | None:
        """The emitted expression as the model STATED it; ``None`` for a malformed number. Every ``<n>`` /
        ``<frac> <p> <q>`` becomes the SimpliPy numeral it states (``2``, ``3/2``) and ``<constant>`` stays a
        free parameter (:meth:`_realize_numerals`)."""
        return self._realize_numerals(encoded_expression)

    def _realize_numerals(self, encoded_expression: list[int]) -> list[str] | None:
        """Spelled numbers become SimpliPy numerals (:func:`flash_ansr.utils.numerals.realize_numbers`, both
        constants formats), then the expression decode's own filter applies (special tokens dropped unless they are
        expression content). ``None`` when a number is malformed (a ``<frac>`` without two integers in lowest terms,
        a digit or ``<e>`` token that continues no integer): it is never what training wrote, so the beam is not a
        candidate."""
        from flash_ansr.utils.numerals import realize_numbers

        tokens = [self.tokenizer.idx2token[int(index)] for index in encoded_expression]
        realized = realize_numbers(tokens)
        if realized is None:
            return None
        specials = set(self.tokenizer.special_tokens)
        keep = set(self.tokenizer.EXPRESSION_SPECIAL_TOKENS)
        return [token for token in realized if token not in specials or token in keep]

    def _postprocess_sampled(
        self,
        completed_sequences: list[list[int]],
        completed_scores: list[float],
        *,
        simplify: bool = True,
        unique: bool = True,
        valid_only: bool = True,
        eos_token: int | None = None,
        verbose: bool = False,
        simplify_map: dict[tuple, list] | None = None,
    ) -> tuple[list[list[int]], list[float], list[bool]]:
        """Post-process raw sampled sequences -> (sequences, scores, is_valid): extract the
        <expression>, (optionally) simplify, dedup on the (simplified) expression, re-encode, sort by
        score desc. EXTRACTED VERBATIM from ``sample_top_kp`` so the default (``simplify_map=None``)
        path is byte-identical to the legacy inline post-loop.

        ``simplify_map`` (raw-expression-tuple -> simplified-expression) lets the caller precompute
        every simplipy.simplify() call in ONE parallel pass and pass the results in; the per-expression
        engine.simplify() is then a dict lookup with the SAME values, so the output stays byte-identical.
        """
        simplify = validate_simplify(simplify)
        if eos_token is None:
            eos_token = self.tokenizer['<eos>']

        filtered_sequences: list[list[int]] = []
        filtered_scores: list[float] = []
        filtered_is_valid: list[bool] = []
        seen_expressions: set[tuple[str, ...]] = set()

        pbar_post = tqdm(zip(completed_sequences, completed_scores), total=len(completed_sequences), disable=not verbose, desc="Post-processing", smoothing=0.0)
        for seq, score in pbar_post:
            try:
                encoded_expression, before, after = self.tokenizer.extract_expression_from_beam(seq)
            except (ValueError, IndexError):
                continue

            # Validity, simplification and dedup judge the REALIZED expression (numbers as the
            # numerals they spell); the sequence handed on is always the one the model emitted.
            # THE KEY MAY BE LOSSY, THE PAYLOAD MAY NOT: the canonical
            # form below is a DEDUP KEY and nothing else, so a spelled exponent beside a bare
            # `<constant>` reaches the refiner as spelled.
            raw_expression = list(encoded_expression)
            realized = self._realize_emission(encoded_expression)
            if realized is None:
                continue                       # malformed number: not a candidate
            # Integer-factor sugar states a KNOWN number: `mult4` is `* 4`, never `* <constant>`.
            expression = cast(list[str], self.tokenizer.constantify_expression(realized, exact=True))

            if self.simplipy_engine.is_valid(expression) and len(expression) > 1:
                if simplify is True:
                    raw_key = tuple(expression)
                    if simplify_map is not None and raw_key in simplify_map:
                        expression = simplify_map[raw_key]            # precomputed (parallel) -> same value
                    else:
                        try:
                            expression = simplify_realized(self.simplipy_engine, expression)
                        except NonFiniteExpressionError:
                            # Dropped, NOT recorded as an invalid candidate: the raw sequence IS a
                            # valid expression (it is the simplification that is unusable), so
                            # filing it under `is_valid=False` would mislabel it in the ledger --
                            # `build_candidate_ledger` re-runs validity on non-fitted candidates
                            # and would classify it FIT_FAILED anyway. Counted instead.
                            record_non_finite_drop()
                            continue

                # The key IS the canonical emitted expression -- numbers included, since they are
                # part of what was proposed. Three beams emitting 2.0 / 3.7 / -11.25 for the same
                # `* <constant> x1` stay three candidates, and so do x**2 and x**3 of one shape.
                expression_tuple = tuple(expression)
                if unique and expression_tuple in seen_expressions:
                    continue

                # The candidate is the sequence the model emitted, always. Nothing is re-encoded, so
                # a canonical form carrying a bare numeral (`pow x1 2`) can no longer be lost to a
                # vocabulary that has no numeral tokens -- that drop path is gone with the round-trip.
                filtered_sequences.append(before + raw_expression + after)
                filtered_scores.append(score)
                filtered_is_valid.append(True)

                if unique:
                    seen_expressions.add(expression_tuple)

            elif not valid_only:
                try:
                    end_idx = seq.index(eos_token) + 1
                    filtered_sequences.append(seq[:end_idx])
                except ValueError:
                    filtered_sequences.append(seq)
                filtered_scores.append(score)
                filtered_is_valid.append(False)

        sorted_order = sorted(range(len(filtered_scores)), key=lambda i: filtered_scores[i], reverse=True)  # type: ignore[arg-type]
        final_sequences = [filtered_sequences[i] for i in sorted_order]
        final_scores = [filtered_scores[i] for i in sorted_order]
        final_is_valid = [filtered_is_valid[i] for i in sorted_order]

        return final_sequences, final_scores, final_is_valid

    def extract_valid_raw_expressions(self, completed_sequences: list[list[int]]) -> list[list[str]]:
        """The cheap (serial) half of post-processing: the RAW (pre-simplify) decoded expressions of
        the sequences that are valid (is_valid and len>1). Used by the chunked path to gather every
        expression that WILL be simplified, so they can be simplified in one parallel pass. The
        returned values are exactly the ``expression`` at the simplify() call site (keys into the map)."""
        out: list[list[str]] = []
        for seq in completed_sequences:
            try:
                enc, _before, _after = self.tokenizer.extract_expression_from_beam(seq)
            except (ValueError, IndexError):
                continue
            realized = self._realize_emission(enc)
            if realized is None:
                continue
            expression = cast(list[str], self.tokenizer.constantify_expression(realized, exact=True))
            if self.simplipy_engine.is_valid(expression) and len(expression) > 1:
                out.append(expression)
        return out

    def save(self, directory: str, config: dict[str, Any] | str | None = None, reference: str = 'relative', recursive: bool = True, errors: Literal['raise', 'warn', 'ignore'] = 'warn') -> None:
        """Save the model's state dict (and optionally its config) to ``directory``.

        Parameters
        ----------
        directory : str
            Destination directory (created if missing). The weights are written to
            ``model.safetensors`` and, when ``config`` is given, the config to ``model.yaml``.
        config : dict[str, Any] or str or None, optional
            Config mapping or path to copy alongside the weights. If ``None``, no config is
            written and ``errors`` governs the response.
        reference : str, optional
            How referenced sub-config paths are stored (``'relative'`` by default).
        recursive : bool, optional
            Recursively resolve and copy referenced configs. Defaults to True.
        errors : {'raise', 'warn', 'ignore'}, optional
            Behaviour when ``config`` is ``None``: raise, warn (default), or silently proceed.
        """

        directory = substitute_root_path(directory)

        os.makedirs(directory, exist_ok=True)

        save_weights(self, directory)

        # Copy the config to the directory for best portability
        if config is None:
            if errors == 'raise':
                raise ValueError("No config specified, saving the model without a config file. Loading the model will require manual configuration.")
            if errors == 'warn':
                warnings.warn("No config specified, saving the model without a config file. Loading the model will require manual configuration.")
        else:
            save_config(
                load_config(config, resolve_paths=True),
                directory=directory,
                filename='model.yaml',
                reference=reference,
                recursive=recursive,
                resolve_paths=True)

    @classmethod
    def load(cls, directory: str) -> tuple[dict[str, Any], "FlashANSRModel"]:
        """Load a model and its config from a directory previously written by :meth:`save`.

        Parameters
        ----------
        directory : str
            Directory containing ``model.yaml`` and ``model.safetensors``.

        Returns
        -------
        tuple[dict[str, Any], FlashANSRModel]
            The loaded config and the model with its weights restored.
        """
        directory = substitute_root_path(directory)

        config_path = os.path.join(directory, 'model.yaml')

        model = cls.from_config(config_path)
        load_weights(model, directory)

        return load_config(config_path), model
