"""Per-point outlier scores from the trained outlier head.

`FlashANSR.score_outliers` is a thin method over :func:`score_outliers`; the work lives here so the estimator does
not carry a second copy of the encoder-input packing.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from flash_ansr.data.error_bars import assemble_data, mark_absent
from flash_ansr.preprocessing.prompt_serialization import CapabilityUnavailable
from flash_ansr.utils.numeric import NUMERIC_DTYPE_NP
from flash_ansr.utils.tensor_ops import pad_input_set


def _require(tokenizer: Any, token: str, verb: str) -> int:
    """Resolve ``token`` or refuse the verb before any compute is spent."""
    if token not in tokenizer:
        raise CapabilityUnavailable(
            f"{verb}() needs the {token} token, which this checkpoint's vocabulary does not "
            f"contain. This harness serves v24 checkpoints only.")
    return int(tokenizer[token])


def _encoder_batch(X: np.ndarray, y: np.ndarray, n_variables: int,
                   device: torch.device | str, error_bars: bool = False,
                   absent_inputs: str = "nan_bits") -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ``(X, y)`` into the (1, n_points, n_variables + 1) tensor the encoder reads (three times as wide, with
    NaN bars, for a model built with ``encoder_error_bars``). For a model that reads absent inputs as zeros
    (``absent_inputs="zero"``), the columns past the problem's own are NaN, as in training."""
    x_arr = torch.as_tensor(np.asarray(X, dtype=NUMERIC_DTYPE_NP))
    y_arr = torch.as_tensor(np.asarray(y, dtype=NUMERIC_DTYPE_NP)).reshape(-1, 1)
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(-1, 1)
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f"X and y must agree on the number of points, got {x_arr.shape[0]} and {y_arr.shape[0]}.")
    if not bool(torch.isfinite(y_arr).all()):
        raise ValueError("y contains non-finite values; drop or impute them before scoring.")

    x_padded = torch.as_tensor(pad_input_set(x_arr, n_variables))
    if absent_inputs == "zero":
        x_padded, _ = mark_absent(x_padded, None, int(x_arr.shape[1]))
    data = assemble_data(x_padded, y_arr, None, error_bars=error_bars)
    data = data.unsqueeze(0).to(device)
    attn_mask = torch.ones(1, data.shape[1], dtype=torch.bool, device=device)
    return data, attn_mask


def score_outliers(estimator: Any, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-point outlier probability from the trained outlier head.

    Not a sampled decode: one deterministic forward pass through a sigmoid head, so one call is the
    answer, not a draw.

    Parameters
    ----------
    estimator : FlashANSR
        The loaded estimator.
    X, y : array-like
        The support set to score. One probability is returned per point.

    Returns
    -------
    np.ndarray
        Shape ``(n_points,)``, each entry in ``[0, 1]``.

    Raises
    ------
    CapabilityUnavailable
        If the checkpoint was built without an outlier head.

    Notes
    -----
    The head reads the DATA-SET ENCODER only, so a score conditions on ``(X, y)`` and never on any
    expression -- it asks "could a function have produced this point set", not "does this point fit
    that formula". Two measured caveats belong with any number it produces: the published
    AUROC 0.9888 is POOLED over instances and in-distribution, while per-problem behaviour is far
    weaker; and the head degrades sharply above roughly 10% contamination, the ceiling it was
    trained under.
    """
    model = estimator.flash_ansr_model
    head = getattr(model, "outlier_head", None)
    if head is None:
        raise CapabilityUnavailable(
            "score_outliers() needs a checkpoint trained with an outlier head; this model.yaml "
            "declares outlier_head: false (or omits it).")

    tokenizer = model.tokenizer
    bos = _require(tokenizer, "<bos>", "score_outliers")
    eos = _require(tokenizer, "<eos>", "score_outliers")

    device = model.device
    data, attn_mask = _encoder_batch(X, y, estimator.n_variables, device,
                                     error_bars=bool(getattr(model, "encoder_error_bars", False)),
                                     absent_inputs=getattr(model, "encoder_absent_inputs", "nan_bits"))

    # A minimal <bos> <eos> decoder input: the head reads point_representations, which the ENCODER
    # populates, so the decoder side only has to be well-formed, never meaningful.
    ids = torch.tensor([[bos, eos]], dtype=torch.long, device=device)

    model.eval()
    with torch.no_grad():
        model(ids, data, data_attn_mask=attn_mask)
        representations = model.point_representations
        if representations is None:
            raise RuntimeError(
                "The encoder did not expose point_representations; the checkpoint declares an "
                "outlier head but the forward pass did not populate it.")
        probabilities = torch.sigmoid(head(representations).squeeze(-1))

    return probabilities.detach().cpu().numpy().reshape(-1)
