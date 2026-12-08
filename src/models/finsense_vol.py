"""FinSense-Vol: BiLSTM encoder + Dynamic Gated Fusion + Temporal Attention.

This module implements the project's second core contribution.  The pieces are
kept small enough to inspect individually, because two of them (the gate and the
attention weights) are also the explainability artefacts that Member 5 plots and
Member 4 discusses in the ablation study.

Fusion variants
---------------
``gated``        full model - a per-timestep gate mixes technical and sentiment
                 representations according to the current market state.
``concat``       ablation - simply concatenate the two streams and let the
                 BiLSTM sort it out (no gate).
``market_only``  ablation - price-only variant, sentiment branch disabled.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedFusionUnit(nn.Module):
    """Per-timestep gate balancing technical and sentiment representations.

    ``g = sigmoid(W [h_t ; s_t])``
    ``out_t = g * h_t + (1 - g) * s_t``

    A scalar gate per timestep (rather than per sequence) keeps the interpretable
    story: on earnings or policy-shock days the gate should open towards the news
    stream, on calm days towards price momentum.
    """

    def __init__(self, hidden: int, n_sentiment: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.sentiment_proj = nn.Sequential(
            nn.Linear(n_sentiment, hidden),
            nn.Tanh(),
        )
        self.gate_layer = nn.Linear(hidden * 2, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, market_repr: torch.Tensor, sentiment: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        # market_repr: [B, T, H]  sentiment: [B, T, Fs]
        projected = self.sentiment_proj(sentiment)
        gate = torch.sigmoid(self.gate_layer(torch.cat([market_repr, projected], dim=-1)))
        fused = gate * market_repr + (1.0 - gate) * projected
        return {"fused": self.dropout(fused), "gate": gate.squeeze(-1)}


class TemporalAttention(nn.Module):
    """Bahdanau-style additive attention over the encoded window."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden)
        self.score = nn.Linear(hidden, 1)

    def forward(self, encoded: torch.Tensor) -> Dict[str, torch.Tensor]:
        energy = self.score(torch.tanh(self.proj(encoded)))  # [B, T, 1]
        weights = torch.softmax(energy.squeeze(-1), dim=-1)  # [B, T]
        context = torch.bmm(weights.unsqueeze(1), encoded).squeeze(1)  # [B, H]
        return {"context": context, "attention": weights}


class FinSenseVol(nn.Module):
    """Multimodal encoder with gated fusion, temporal attention and two heads."""

    def __init__(
        self,
        n_market: int,
        n_sentiment: int,
        hidden: int = 64,
        dropout: float = 0.2,
        fusion: str = "gated",
        attention: bool = True,
        head_hidden: int = 64,
    ) -> None:
        super().__init__()
        if fusion not in {"gated", "concat", "market_only"}:
            raise ValueError(f"Unknown fusion mode '{fusion}'")
        if fusion != "market_only" and n_sentiment <= 0:
            fusion = "market_only"

        self.fusion = fusion
        self.use_attention = attention
        self.n_sentiment = n_sentiment

        self.encoder = nn.LSTM(
            input_size=n_market,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        encoded_dim = hidden * 2

        if fusion == "gated":
            self.fusion_unit: Optional[GatedFusionUnit] = GatedFusionUnit(
                encoded_dim, n_sentiment, dropout=dropout
            )
        else:
            self.fusion_unit = None
        if fusion == "concat":
            self.concat_proj = nn.Linear(encoded_dim + n_sentiment, encoded_dim)
            self.concat_act = nn.Tanh()
        else:
            self.concat_proj = None
            self.concat_act = None

        self.attention: Optional[TemporalAttention] = (
            TemporalAttention(encoded_dim) if attention else None
        )
        self.pool_dropout = nn.Dropout(dropout)
        self.trunk = nn.Sequential(
            nn.Linear(encoded_dim, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.trend_head = nn.Linear(head_hidden, 1)
        self.vol_head = nn.Linear(head_hidden, 1)

        # Residual linear path straight from the last session's features to the
        # volatility output.  Forward volatility is dominated by the *level* of
        # recent realised volatility, which is essentially a linear relationship;
        # this shortcut lets that part pass through untouched while the deep
        # branch only learns the multimodal correction.  Without it the network
        # has to rediscover "recent vol predicts future vol" from scratch and,
        # under early stopping, does worse than a plain ridge regression.
        skip_dim = n_market + (n_sentiment if fusion != "market_only" else 0)
        self.vol_skip = nn.Linear(skip_dim, 1)
        nn.init.zeros_(self.vol_skip.weight)
        nn.init.zeros_(self.vol_skip.bias)

    def _fuse(
        self, market_repr: torch.Tensor, sentiment: Optional[torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        if self.fusion == "market_only" or sentiment is None or sentiment.size(-1) == 0:
            return {"fused": market_repr, "gate": None}
        if self.fusion == "concat":
            assert self.concat_proj is not None and self.concat_act is not None
            merged = torch.cat([market_repr, sentiment], dim=-1)
            return {"fused": self.concat_act(self.concat_proj(merged)), "gate": None}
        assert self.fusion_unit is not None
        return self.fusion_unit(market_repr, sentiment)

    def forward(
        self,
        market: torch.Tensor,
        sentiment: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        encoded, _ = self.encoder(market)  # [B, T, 2H]
        fusion_out = self._fuse(encoded, sentiment)
        fused = fusion_out["fused"]

        if self.attention is not None:
            attn_out = self.attention(fused)
            context = attn_out["context"]
            attention = attn_out["attention"]
        else:
            context = fused.mean(dim=1)
            attention = None

        hidden = self.trunk(self.pool_dropout(context))

        skip_input = market[:, -1, :]
        if (
            self.fusion != "market_only"
            and sentiment is not None
            and sentiment.size(-1) > 0
        ):
            skip_input = torch.cat([skip_input, sentiment[:, -1, :]], dim=-1)
        vol_pred = self.vol_head(hidden) + self.vol_skip(skip_input)

        output: Dict[str, torch.Tensor] = {
            "trend_logit": self.trend_head(hidden),
            "vol": vol_pred,
        }
        if attention is not None:
            output["attention"] = attention
        gate = fusion_out.get("gate")
        if gate is not None:
            output["gate"] = gate
        return output

    @torch.no_grad()
    def predict_proba(
        self,
        market: torch.Tensor,
        sentiment: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Convenience wrapper returning probabilities instead of logits."""
        out = self.forward(market, sentiment)
        out["trend_prob"] = F.sigmoid(out["trend_logit"])
        return out
