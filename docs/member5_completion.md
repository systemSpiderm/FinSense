# Member 5 final handover

The independent Phase A review accepted the historical dashboard and verified the NVIDIA earnings case. The dashboard, English report and editable presentation use Member 4’s corrected `eligible_news_v2` archive at commit `a19484a`. The local branch is `feature/member-5-demo`. The team can present the results from the review ZIP without access to GitHub, model weights or a GPU. [Corrected archive](https://github.com/systemSpiderm/FinSense/tree/a19484a/results/member4/review_v2/robustness)

**Rehearsal copies.** Use the report and presentation linked below for the supplementary review. The ZIP still contains the independently reviewed `bbfc266` materials. Its replacement follows the Unicode integration check.

## Deliverables

| Item | Location | Contents |
|---|---|---|
| Course report | [PDF](final_report.pdf) · [Editable text](final_report.md) | Seven pages with research questions, chronological splits, uncertainty, ablations, event study, backtests, limitations and sources |
| Presentation | [PowerPoint](presentation.pptx) | Fourteen slides based on the supplied EconGym master. Each slide has an English presenter note, speaking time and evidence reference. |
| Historical dashboard | [Entry point](../app/streamlit_app.py) · [Walkthrough](member5_dashboard.md) · [Dependencies](../app/requirements.txt) | Seven pages covering market history, sentiment decay, forecasts, evaluation, ablations, portfolios and model diagnostics |
| Event study | [Figure](figures/nvda_2023-05-25.png) · [Export script](../src/visualize_attention.py) | Attention, market gate and eligible headlines for the same stock, forecast origin, model and seed |
| Review ZIP | `delivery/FinSense-Member5.zip` in the working checkout | Runnable dashboard, corrected archive, required data, course materials, dashboard tests and a short start guide |

## Rehearsal

Extract the ZIP and enter `FinSense-Member5/`, or use the root of the checkout. With Python 3.11, install the dashboard dependencies once and start Streamlit.

```bash
python -m pip install -r app/requirements.txt
python -m streamlit run app/streamlit_app.py
```

Open the local address printed by Streamlit. On the project server, the existing dashboard environment can launch the app with the command below. For remote viewing, forward port 18505 from that server to the same port on the presenter's computer and open `http://127.0.0.1:18505`.

```bash
/data/share/miniconda3/envs/fairness/bin/python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 18505
```

The 12-minute slot allocates 11 minutes to speech and one minute to handoffs or opening the demo. Timing is a rehearsal budget. Slide 13 includes an offline screenshot for WPS.

| Speaker | Slides | Subject |
|---|---:|---|
| Host · 0:30 | 1 | Research question and introduction |
| Member 1 · 2:00 | 2–3 | Market panel, targets and date splits |
| Member 2 · 2:00 | 4–5 | Headline eligibility, daily sentiment and decay |
| Member 3 · 2:00 | 6–7 | Market and sentiment branches, attention, training objectives and model configurations |
| Member 4 · 2:00 | 8–10 | Pooled and within-stock performance, ablations and portfolio comparisons |
| Member 5 · 2:00 | 11–13 | NVIDIA earnings, diagnostic weights and dashboard replay |
| Host · 0:30 | 14 | Conclusion and questions |

For slide 13, open **Model diagnostics** with **2023 → Full joint model → Seed 42 → NVDA → 2023-05-25**. The forecast is **42.1%** annualised volatility over May 26–June 2. The realised value is **68.8%**. Four May 24 headlines first became eligible on May 25. Move the origin to May 24 to see the earlier forecast of **34.3%** and the realised **163.6%** for the window that includes the May 25 price jump. Both the information set and the target window change. The **0.729** final market gate and **4.55%** final-session attention weight describe the fitted model. [Event figure](figures/nvda_2023-05-25.png) · [NVIDIA release](https://nvidianews.nvidia.com/news/nvidia-announces-financial-results-for-first-quarter-fiscal-2024)

To export the case directly, run the following from the checkout or extracted review bundle.

```bash
python src/visualize_attention.py --year 2023 --model full --seed 42 --ticker NVDA --date 2023-05-25 --out nvda_case.png
```

## Completion and verification

| Stage | Outcome |
|---|---|
| 0 · Repository and data inventory | Checked the branch stack and manifests. The corrected archive supplies 132 validation/test identities, including 66 test identities across three periods. |
| 1–2 · App and data loading | Separated Streamlit routing, views, plotting and local data access. Matched the market and sentiment panels on all 7,230 stock-date keys. Validated 76,450 forecast rows over 3,475 distinct test stock-days. |
| 3–5 · Historical dashboard | Completed all seven pages and their stock, date, model, seed, portfolio and cost controls. Checked the signed scores, unavailable states, exposure comparisons and headline timing. The earlier milestone is in the [Phase A report](member5_phase_a_report.md). |
| 6–7 · Archive integration | Verified run identity, native prediction row order, date, ticker and array dimensions. For legacy object-key NPZs, checked the published NPZ and paired forecast fingerprints. Across 66 test runs, 27 have both attention and gate, nine have attention alone and 30 have neither. A synthetic regression fixture covers the gate-only case. |
| 8 · Checkpoint inference | Delivered historical replay. Checkpoint inference requires compatible trained weights. The approved inference contract is documented below. |
| 9 · End-to-end checks | All **87 tests on the Member 5 branch** passed, including **39 dashboard tests**. The same 39 dashboard tests passed from a fresh extraction of the ZIP in the presentation environment. The offline startup test opened every page with outbound connections and checkpoint access blocked. |
| Delivery | Rendered the seven-page A4 report and all 14 slides. Checked PowerPoint package integrity, internal relationships and presenter notes in slide order. Chromium displayed the actual NVDA case at 1350 × 950 and 390 × 844 with no horizontal page overflow. |

The dashboard tests recompute MAE and RMSE from every test CSV and compare them with the matching archived metrics. They cover missing files, mismatched identities, modified forecast values, reversed native rows, optional channels and direction provenance. The full repository suite used the server’s `train_env` Python. In the review ZIP, install `pytest` alongside the dashboard requirements to run the dashboard suite independently.

An isolated checkout combining approved Member 3 commit `90888a1`, approved Member 4 commit `c350c98` and the Member 5 changes passed **306 tests**. All 845 protected tracked files matched the verified `a19484a` base.

The ZIP passed its file-integrity checks. In a fresh extraction outside the Git checkout, all 39 dashboard tests passed and the case export reproduced the supplied PNG byte for byte. The server preview also returned HTTP 200 at its local Streamlit health endpoint.

```bash
python -m pytest -q tests/test_dashboard.py
# Full repository checkout with the project's development dependencies
python -m pytest -q
```

The full model’s corrected mean pooled R² was **0.264, 0.287 and 0.182**, and within-stock R² was **−0.087, 0.011 and −0.160** for 2021, 2022 and 2023 respectively. The 0.290 value circulated earlier for 2022 belongs to the earlier feature policy. The report, slides and dashboard all use 0.287. [Corrected seed summaries](../results/member4/review_v2/robustness/seed_summary.csv) · [Member 4 review response](review_response.md)

## Upstream integration and remaining materials

| Item | Verified status | Effect on this delivery |
|---|---|---|
| Member 3 | Approved PR #4 at `90888a1` validates ordered features, scaler statistics and trusted calendars. | The shipped dashboard replays stored outputs. No compatible trained checkpoint is distributed with the package. |
| Maturity policy | `processed_v1` remains the default. With `raw_calendar_v2`, the 2023 count can reach 1,020 at the October 31 cutoff. | The report, slides and dashboard use the published 1,010 test stock-days per run, with the last origin on October 20. |
| Member 4 | Approved PR #2 at `c350c98` provides resume receipts, explicit direction provenance, and independent attention and gate handling. | The adapter supports completed v3 historical studies with matching inputs. The course figures and demo default use the verified v2 archive. |
| Optional diagnostics | The historical archive contains 36 test sidecars. Existing consumer tests cover individual channels and missing diagnostics. | The coordinated test requires the updated Member 3 exporter and Member 4’s receipt and manifest writers. Gate-only production export remains deferred. |
| Independent review | Natalia independently passed 39 historical dashboard cases in both the checkout and extracted ZIP, plus 262 combined targeted cases. She accepted the forecast-integrity correction. | The report and presentation changes are ready for her review. The final Unicode integration and updated ZIP are pending. |

The original datasets, sentiment outputs, model and evaluation code, and archived experiments retain their upstream bytes. [Member 3 correction](https://github.com/systemSpiderm/FinSense/pull/4) · [Member 4 correction](https://github.com/systemSpiderm/FinSense/pull/2) · [Historical handover](phase5_handover.md)

## Supplementary review and delivery status

The material revision is `b6c36ad131c2f2de9dd443ac879c5eb60d4995a7` on PR #5 against `feature/member-4-evaluation`. Natalia is the sole requested reviewer. [Material commit](https://github.com/systemSpiderm/FinSense/commit/b6c36ad131c2f2de9dd443ac879c5eb60d4995a7) · [Member 5 review](https://github.com/systemSpiderm/FinSense/pull/5)

| Modified file | Verified revision |
|---|---|
| `README.md` | Section 2 describes the gate as mixing learned representations and attention as temporal pooling. Both languages distinguish session weights from evidence of headline causality. |
| `docs/final_report.md` | Page 2 identifies the replacement count, experimental three-session half-life and pinned FinBERT revision. Page 5 identifies the four May 24 headlines, including a preview, and May 25 as their first eligible session. Page 7 distinguishes the archive, reviewed materials and subsequent revision, with the original 1,010-observation sample. |
| `docs/final_report.pdf` | Regenerated and checked all seven A4 pages. Verified the requested text on pages 2, 5 and 7. |
| `docs/presentation.pptx` | Slide 2 qualifies the volatility label. Slides 11 and 12 identify the two forecast origins and first eligible session. Slide 13 preserves the original screenshot and adds three 41-point values. Slide 14 displays the conclusion about inconsistent sentiment gains and unreliable direction prediction. |
| `docs/member5_completion.md` | Records these revisions, their validation and the remaining producer dependency. |

LibreOffice 7.6 rendered all 14 slides. The edited slide text was present in the rendered pages, the screenshot image matched the reviewed slide byte for byte, and the presenter notes matched on every slide. The two host slots total one minute, each member has two minutes, and handoffs use the remaining minute. Native WPS rendering is unverified.

The current checkout passed all **39 historical dashboard tests**. All **845 protected files** match their Git blobs at `a19484a994b2dec789f04407c1edd7152e35a02c`. The archive contains **132 forecast CSVs**, **72 diagnostic NPZs** and **1,386 extended backtest scenarios**. The 2023 test audit records **1,010 stock-days** through the October 20 forecast origin.

### Diagnostic integration dependency

The reviewed dashboard revision is `bbfc266e8f983cdb4c0260d0006cbc1742999920`. Member 3’s approved exporter at `90888a122a5bcc10d1d64613c1fe326597965853` writes object-array row keys. A scratch reproduction used an untrained checkpoint, that exporter, Member 4’s receipt and manifest code at `c350c9890d3a50d81f2bee90e5dde52b9d885be7`, and the dashboard reader. The transport check failed when NumPy read the keys with `allow_pickle=False`. This check concerns newly generated diagnostics. The verified historical archive continues to replay.

Member 3 has been asked to publish the Unicode correction and supply its SHA. Final combined test counts and the replacement ZIP will follow verification against that commit. [Coordination on PR #4](https://github.com/systemSpiderm/FinSense/pull/4#issuecomment-7553162856)
