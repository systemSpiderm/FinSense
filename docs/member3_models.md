# Member 3 — Deep learning models, training pipeline and evaluation

Owner: Member 3.
Code: `src/dataset.py`, `src/models/`, `src/train.py`, `src/inference.py`,
`src/metrics.py`, `src/run_experiments.py`.
Diagnostics: `analysis/` (historical — see Section 6).
Archived evidence: `results/` (Member 3), `results/member4/review_v2/` (Phase 4).

This document describes the model module as it stands after the Phase 4 review.
The corrected Phase 4 evaluation supersedes the numbers in the original version
of this file; Section 5 points to the authoritative record.

---

## 1. Deliverables

| File | Purpose |
| :--- | :--- |
| `src/dataset.py` | Feature contract, versioned policies, windowing, leakage guards, train-only scaling |
| `src/models/baselines.py` | `MLPBaseline`, `LSTMBaseline`, `BiLSTMConcat` |
| `src/models/finsense_vol.py` | `FinSenseVol`: BiLSTM + gated fusion + temporal attention + two heads |
| `src/train.py` | Training loop, BCE + λ·MSE, early stopping, checkpoints |
| `src/inference.py` | Checkpoint contract validation and prediction export |
| `src/metrics.py` | Shared metric implementations |
| `src/run_experiments.py` | Reproducible experiment matrix with archive protection |
| `tests/test_models.py`, `tests/test_inference.py` | Model, inference and contract tests |
| `tests/test_member3_maturity.py`, `tests/test_member3_runner.py` | Maturity-policy and runner-protection tests |

Checkpoints are not tracked by Git. They are reproducible in about one minute per
model on CPU (Section 9).

## 2. Model structure

```
market[B,T,23] ──BiLSTM(64)──> h_t[B,T,128] ─┐
                                              ├─ gated fusion ─> fused ─> attention ─> context
sentiment[B,T,7] ──Linear+Tanh──> s_t[B,T,128]┘                                        │
                                                                            trend head │ volatility head
                                                                                       │ (+ linear skip)
```

Three implementation details matter for interpretation:

1. **Per-timestep gate.** `g_t = σ(W[h_t ; s_t])` and `fused_t = g_t·h_t + (1−g_t)·s_t`.
   A larger `g_t` means a larger **market-branch mixing coefficient** for that
   session; it does not mean the market features were more important in a causal
   sense.
2. **Additive temporal attention.** `α_t = softmax(vᵀ tanh(W·fused_t))`. The
   weights describe how the window is pooled into one context vector.
3. **Volatility skip connection.** The last session's raw features are linearly
   connected to the volatility output. Forward volatility is dominated by the
   level of recent realised volatility, which is close to linear; without the
   shortcut the network loses to a ridge regression under early stopping. Because
   of this path, gate and attention values **do not** explain the complete
   prediction.

Parameter counts stay below 100k, so the models train on CPU.

## 3. Data, policies and leakage guards

**Feature contract.** Two versioned policies are defined in `dataset.py`:

| Policy | Market inputs | News source |
| --- | --- | --- |
| `eligible_news_v2` | 22 features; 23 with `eligible_news_count_log` for multimodal models | `sentiment_news_count` (next-session eligible) |
| `legacy_v1` | 23 features including `news_count_log` | Member 1 `news_count` |

`eligible_news_v2` is the default for new training. Strict market-only models
use the 22 market features and never read sentiment files.

**Sentiment channels.** `sentiment_pos_mean`, `sentiment_neg_mean`,
`sentiment_neu_mean`, `sentiment_polarity`, `sentiment_pos_decay`,
`sentiment_neg_decay`, `sentiment_decay_net`.

**Availability rule.** The corrected feature policy applies a conservative
next-trading-session availability rule. Exact publication timestamps and
timezones remain unavailable, so this remains a date-level assumption rather than
a guarantee.

**Splits.** A sample ends at `t`, but its `target_vol_5d` label uses returns
`t+1 … t+5`. Samples are therefore assigned to train/validation/test by the date
on which the label is *realised*, and forecast origins are purged at the split
boundaries so a forecast never predates the labels used to fit or select its
model. Validation and test rows also require complete labels.

**Target maturity policies** (`dataset.py`):

| Policy | Behaviour |
| --- | --- |
| `processed_v1` (default) | Maturity from row positions in the processed panel. Reproduces historical runs exactly. |
| `raw_calendar_v2` (opt-in) | Maturity read from `data/raw/market_ohlcv_raw.csv`, so labels that complete after the processed panel ends are still evaluated. |

`raw_calendar_v2` recovers the ten observations whose labels mature on 2023-10-30
and 2023-10-31 (five tickers × two origins). With the extended cutoff of
2023-12-31 it yields 1,020 test rows instead of 1,010. Because it changes the
evaluated sample keys, it is opt-in and must be versioned separately in any future
report. Future prices are used only to determine completeness; they never enter
feature tensors or scalers.

**Trusted session calendar.** Maturity is counted on an expected session
sequence, so that calendar must be trustworthy. There are two cases:

* **Bundled dataset (default).** `data/raw/market_ohlcv_raw.csv` is recognised by
  its content digest (`BUNDLED_RAW_CALENDAR_SHA256`, computed over LF-normalised
  bytes so checkouts agree). Its own session union is accepted, which is why the
  default run needs no extra argument. Trust follows the bytes, not the path: a
  modified copy is not the bundled dataset.
* **Replacement OHLCV data.** Any other file — a copy with a session removed, a
  corrected re-download, a different vendor export — must be accompanied by an
  independently established reference calendar. The union of the replacement
  file's own dates is never treated as proof of completeness.

A trusted reference calendar must:

1. come from a source independent of the OHLCV file being validated (for example
   an exchange session list), not from that file's own dates;
2. be a CSV with a `date` column of unique ISO dates, no weekends, no duplicates;
3. cover every session present in the OHLCV file, and preferably extend at least
   five sessions past the last forecast origin so the final labels can mature —
   sessions missing from the reference simply remain immature and are excluded.

```bash
python src/train.py --model finsense_vol --maturity-policy raw_calendar_v2 \
  --raw-calendar path/to/replacement_ohlcv.csv \
  --reference-calendar path/to/exchange_sessions.csv
```

The digest of the reference calendar is stored in the checkpoint
(`reference_calendar_digest`) together with `raw_calendar_identity`
(`bundled` or `replacement`), and inference refuses to run without a matching
`--reference-calendar`. The historical `processed_v1` replay is unaffected.

**Scaling.** Feature and target statistics are fitted on training rows only and
stored in the checkpoint.

## 4. Training protocol

```bash
python src/run_experiments.py --out-dir scratch/member3_run_001 --epochs 50
```

The destination must not already exist: every run gets a fresh directory outside
`results/`, which the runner refuses.

- AdamW, `lr=5e-4`, `weight_decay=1e-4`, gradient clipping 5.0, `ReduceLROnPlateau`
- Loss `BCEWithLogits(trend) + 5.0 × MSE(vol)`; λ = 5 was chosen on validation
- Early stopping on validation loss, patience 12, seed 42

## 5. Results — corrected Phase 4 record

The authoritative evaluation is `docs/phase5_handover.md`, with artifacts under
`results/member4/review_v2/` and `results/member4/review_v2/robustness/`.

Full-model pooled volatility R² on the test period, with within-stock R²:

| Test period | Pooled R² | Within-stock R² |
| --- | ---: | ---: |
| 2021 | 0.26398 | −0.08696 |
| 2022 | 0.28666 | +0.01142 |
| 2023 (through October) | 0.18243 | −0.15951 |

The corrected experiments do not demonstrate:

- reliable next-day direction forecasting;
- consistent superiority of the full model over the strict market-only baseline;
- consistent sentiment-fusion or sentiment-decay improvements;
- causal explanations from attention;
- deployable trading superiority.

Pooled R² is inflated by cross-sectional level differences; the within-stock R²
values show that stock-level forecasting remains weak.

The Member 3 archive in `results/` (seven runs, 1,010 legacy-policy test rows)
predates the corrections and is retained only as historical evidence.

## 6. Historical diagnostics (superseded)

The following scripts were exploratory and contain assumptions that no longer
hold, such as the `legacy_v1` feature contract, the processed-panel maturity
calculation and the pre-correction ablation matrix. **Do not present their output
as current scientific evidence.**

| Script | Why it is historical |
| --- | --- |
| `analysis/horizon_probe.py` | Uses `legacy_v1` inputs and the processed-panel horizon |
| `analysis/compare_models.py` | Compares archived legacy predictions only |
| `analysis/mechanism_analysis.py` | Gate/attention diagnostics on the legacy checkpoint set |
| `analysis/signal_probe.py`, `analysis/split_stats.py` | Feature-policy dependent exploratory probes |

For current diagnostics use `results/member4/review_v2/robustness/`
(`attention_diagnostics.csv`, `news_group_metrics.csv`, `bootstrap_reference_seed.csv`,
`methodology_comparison.csv`) and the procedures in `docs/phase5_handover.md`.

## 7. How to read the mechanism results

**Attention and gates.** Attention weights describe temporal pooling, while gate
values describe representation mixing. They do not establish causal feature
importance. In the evaluated checkpoints the attention distribution was close to
uniform and the gate varied little, so heatmaps should be presented descriptively.

**Early stopping.** The best validation checkpoints were selected at epochs 1–2,
while training terminated at epochs 13–14 under patience-based early stopping. A
2022 market distribution shift is a plausible explanation for the early
degradation of validation loss, but it has not been demonstrated as the causal
mechanism.

**Direction forecasting.** The evaluated models did not demonstrate reliable
next-day direction forecasting. This is a statement about the evidence, not a
claim that direction prediction is theoretically impossible.

**Statistical uncertainty.** Compare models with paired performance differences
and confidence intervals computed on the same evaluation keys. Overlapping
intervals, or intervals that contain zero, do not establish statistical
equivalence; they indicate that the available sample does not separate the models.

## 8. Handover

**Member 4.** Prediction CSVs contain `date`, `ticker`, `trend_prob`,
`trend_pred`, `vol_pred`, `next_return`, `trend_true`, `vol_true`. Use the
corrected artifacts under `results/member4/review_v2/`. This module's
`run_experiments.py` refuses to write into archived directories, so re-running it
cannot overwrite Phase 4 evidence.

**Member 5.** NPZ sidecars are written only when an attention array is present,
and contain `attention`, `dates`, `tickers`, plus `gate` when available. A
gate-only export is still an open coordination item: the Phase 4 robustness
runner currently assumes every sidecar contains `attention`.

**Member 2.** All seven sentiment columns are consumed as delivered. Note that
the decay columns are named `*_decay` while the implemented half-life is three
sessions.

## 9. Reproduction

```bash
python -m pytest -q                       # full suite
python src/run_experiments.py --dry-run --only mlp
python src/run_experiments.py --out-dir scratch/member3_run_001 --epochs 50
python src/inference.py --ckpt checkpoints/finsense_vol_gated_attn.pt --split test
```

`run_experiments.py` requires a fresh, non-existent `--out-dir`; destinations
inside `results/` are rejected and a dry run creates nothing. `inference.py`
validates the checkpoint's ordered feature contract, dimensions, scaler
statistics, feature policy, decay setting and maturity policy before any dataset
transformation or file write.
