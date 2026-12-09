# Member 5 final handover

The independent Phase A review accepted the historical dashboard and verified the NVIDIA earnings case. The dashboard, English report and editable presentation use Member 4’s corrected `eligible_news_v2` archive at commit `a19484a`. The local branch is `feature/member-5-demo`. The team can present the results from the review ZIP without access to GitHub, model weights or a GPU. [Corrected archive](https://github.com/systemSpiderm/FinSense/tree/a19484a/results/member4/review_v2/robustness)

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
| Optional diagnostics | All 36 published test sidecars have been checked. The production gate-only exporter remains deferred. | The fixture exercises the same gate-only path as the UI. An authentic producer-to-dashboard gate-only check remains open. |
| Independent review | Natalia accepted the original Phase A historical replay and independently verified all 26 original dashboard tests, including the extracted ZIP. | The follow-up addresses verified integrity and timing issues. Her detailed supplementary comments on the dashboard, report and slides had not been supplied at the time of packaging. Reviewer sign-off on these edits remains open. |

The original datasets, sentiment outputs, model and evaluation code, and archived experiments retain their upstream bytes. [Member 3 correction](https://github.com/systemSpiderm/FinSense/pull/4) · [Member 4 correction](https://github.com/systemSpiderm/FinSense/pull/2) · [Historical handover](phase5_handover.md)

## Proposed GitHub review

**Suggested commit title** — `feat(demo): add historical dashboard and course presentation`

**Suggested PR title** — `Member 5: historical dashboard, NVIDIA case study and course materials`

**Suggested PR description** — Adds an offline Streamlit dashboard for the corrected 2021–2023 test archive, matches forecast rows to optional attention and market gates, and illustrates headline eligibility with NVIDIA’s May 2023 earnings release. Includes the report, editable slides, rehearsal notes and the dashboard regression suite. The package verifies the review_v2 forecast identities and the version-3 producer contract. Please review the event timing, direction labels, portfolio comparisons and presenter assignments.

The review base is `feature/member-4-evaluation`. The intended reviewers are NataliaDeLimaBatista, systemSpiderm, Loong0131 and jqLi1626. [Member 5 changes against the review base](https://github.com/systemSpiderm/FinSense/compare/feature/member-4-evaluation...feature/member-5-demo)
