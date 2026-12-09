"""Baseline architectures (ablation rows 1-3 of the README).

* ``MLPBaseline``      - flattened window, market features only.
* ``LSTMBaseline``     - unidirectional LSTM over market features only.
* ``BiLSTMConcat``     - market and same-day sentiment simply concatenated,
                         encoded by a BiLSTM, no gating and no attention.

These are deliberately simple: their purpose is to isolate how much of the
final gain comes from the gated fusion and the temporal attention rather than
from a bigger network.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn


class _TwoHeadMixin:
    """Shared prediction head: trend classification + volatility regression."""

    def _init_heads(self, in_dim: int, dropout: float, head_hidden: int = 64) -> None:
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.trend_head = nn.Linear(head_hidden, 1)
        self.vol_head = nn.Linear(head_hidden, 1)

    def _predict(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        hidden = self.trunk(features)
        return {
            "trend_logit": self.trend_head(hidden),
            "vol": self.vol_head(hidden),
        }


class MLPBaseline(nn.Module, _TwoHeadMixin):
    """Flatten the whole window and pass it through an MLP."""

    def __init__(
        self,
        n_market: int,
        seq_len: int,
        hidden: int = 128,
        dropout: float = 0.2,
        head_hidden: int = 64,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.n_market = n_market
        self.encoder = nn.Sequential(
            nn.Linear(n_market * seq_len, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self._init_heads(hidden, dropout, head_hidden)

    def forward(
        self,
        market: torch.Tensor,
        sentiment: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        flat = market.reshape(market.size(0), -1)
        return self._predict(self.encoder(flat))


class LSTMBaseline(nn.Module, _TwoHeadMixin):
    """Unidirectional LSTM; the final hidden state feeds both heads."""

    def __init__(
        self,
        n_market: int,
        hidden: int = 64,
        dropout: float = 0.2,
        head_hidden: int = 64,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_market,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.dropout = nn.Dropout(dropout)
        self._init_heads(hidden, dropout, head_hidden)

    def forward(
        self,
        market: torch.Tensor,
        sentiment: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        _, (hidden, _) = self.lstm(market)
        return self._predict(self.dropout(hidden[-1]))


class BiLSTMConcat(nn.Module, _TwoHeadMixin):
    """Naive multimodal fusion: concatenate features at every timestep."""

    def __init__(
        self,
        n_market: int,
        n_sentiment: int,
        hidden: int = 64,
        dropout: float = 0.2,
        head_hidden: int = 64,
    ) -> None:
        super().__init__()
        if n_sentiment <= 0:
            raise ValueError(
                "BiLSTMConcat needs sentiment features; run with --use-sentiment"
            )
        self.n_sentiment = n_sentiment
        self.lstm = nn.LSTM(
            input_size=n_market + n_sentiment,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self._init_heads(hidden * 2, dropout, head_hidden)

    def forward(
        self,
        market: torch.Tensor,
        sentiment: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if sentiment is None or sentiment.size(-1) != self.n_sentiment:
            raise ValueError("BiLSTMConcat requires the sentiment tensor")
        fused_input = torch.cat([market, sentiment], dim=-1)
        _, (hidden, _) = self.lstm(fused_input)
        # hidden: [2, B, H] -> [B, 2H]
        context = torch.cat([hidden[0], hidden[1]], dim=-1)
        return self._predict(self.dropout(context))
