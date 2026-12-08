"""Model zoo for FinSense-Vol.

Every model shares the same call contract so ``src/train.py`` and
``src/inference.py`` can treat them interchangeably::

    out = model(market[B, T, Fm], sentiment[B, T, Fs] | None)
    out["trend_logit"]  -> [B, 1]  raw logit for next-day up/down
    out["vol"]          -> [B, 1]  standardised 5-day forward volatility
    out["attention"]    -> [B, T]  optional temporal attention weights
    out["gate"]         -> [B, T]  optional sentiment gate values
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .baselines import BiLSTMConcat, LSTMBaseline, MLPBaseline
from .finsense_vol import FinSenseVol, GatedFusionUnit, TemporalAttention

__all__ = [
    "MLPBaseline",
    "LSTMBaseline",
    "BiLSTMConcat",
    "FinSenseVol",
    "GatedFusionUnit",
    "TemporalAttention",
    "MODEL_NAMES",
    "build_model",
]

MODEL_NAMES = ("mlp", "lstm", "bilstm_concat", "finsense_vol")


def build_model(
    name: str,
    n_market: int,
    n_sentiment: int,
    seq_len: int,
    hidden: int = 64,
    dropout: float = 0.2,
    fusion: str = "gated",
    attention: bool = True,
) -> nn.Module:
    """Instantiate a model by name.

    ``fusion`` and ``attention`` only affect ``finsense_vol``; they exist so the
    ablation study can be expressed as flags instead of duplicated classes.
    """
    name = name.lower()
    if name == "mlp":
        return MLPBaseline(n_market, seq_len=seq_len, hidden=hidden, dropout=dropout)
    if name == "lstm":
        return LSTMBaseline(n_market, hidden=hidden, dropout=dropout)
    if name == "bilstm_concat":
        return BiLSTMConcat(
            n_market, n_sentiment, hidden=hidden, dropout=dropout
        )
    if name == "finsense_vol":
        return FinSenseVol(
            n_market,
            n_sentiment,
            hidden=hidden,
            dropout=dropout,
            fusion=fusion,
            attention=attention,
        )
    raise ValueError(f"Unknown model '{name}'; expected one of {MODEL_NAMES}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
