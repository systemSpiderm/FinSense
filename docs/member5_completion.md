# Member 5 final handover

The historical dashboard, NVIDIA earnings case, English course report and editable presentation are ready for team review. They all use Member 4’s corrected `eligible_news_v2` archive at commit `a19484a`. The local branch is `feature/member-5-demo`. The team can present the results from the review ZIP without access to GitHub, model weights or a GPU. [Corrected archive](https://github.com/systemSpiderm/FinSense/tree/a19484a/results/member4/review_v2/robustness)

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

Suggested presenter order follows the project responsibilities.

| Speaker | Slides | Subject |
|---|---:|---|
| Member 1 | 1–3 | Question, market panel, targets and date splits |
| Member 2 | 4–5 | Headline eligibility, daily sentiment and decay |
| Member 3 | 6–7 | Market and sentiment branches, attention, training objectives and model configurations |
| Member 4 | 8–10 | Pooled and within-stock performance, ablations and portfolio comparisons |
| Member 5 | 11–14 | NVIDIA earnings, diagnostic weights, dashboard replay and conclusions |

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
| 8 · Checkpoint inference | Delivered historical replay. Checkpoint inference requires the weights and final contracts listed below. |
| 9 · End-to-end checks | All **74 repository tests passed** including **26 dashboard tests**. The 26 dashboard tests also passed in the presentation environment. The offline startup test opened every page with outbound connections and checkpoint access blocked. |
| Delivery | Rendered the seven-page A4 report and all 14 slides. Checked PowerPoint package integrity, internal relationships and presenter notes in slide order. Chromium displayed the actual NVDA case at 1350 × 950 and 390 × 844 with no horizontal page overflow. |

The dashboard tests recompute MAE and RMSE from every test CSV and compare them with the matching archived metrics. They cover missing files, mismatched identities, modified forecast values, reversed native rows, optional channels and direction provenance. The full repository suite used the server’s `train_env` Python. In the review ZIP, install `pytest` alongside the dashboard requirements to run the dashboard suite independently.

The ZIP passed its file-integrity checks. In a fresh extraction outside the Git checkout, all 26 dashboard tests passed and the case export reproduced the supplied PNG byte for byte. The server preview also returned HTTP 200 at its local Streamlit health endpoint.

```bash
python -m pytest -q tests/test_dashboard.py
# Full repository checkout with the project's development dependencies
python -m pytest -q
```

The full model’s corrected mean pooled R² was **0.264, 0.287 and 0.182**, and within-stock R² was **−0.087, 0.011 and −0.160** for 2021, 2022 and 2023 respectively. The 0.290 value circulated earlier for 2022 belongs to the earlier feature policy. All three presentation materials use 0.287. [Corrected seed summaries](../results/member4/review_v2/robustness/seed_summary.csv) · [Member 4 review response](review_response.md)

## Outstanding materials and integration status

| Item | Evidence available at handover | Consequence |
|---|---|---|
| Member 3 checkpoint contract | The published Member 3 head is `e5713ba`. Member 4 already documents partial feature-contract checks at `a19484a`. A subsequent confirmation covering the complete ordered market and sentiment features, scaler validation and compatible trained weights was unavailable. No trained model checkpoint was present in the checkout. | The dashboard uses the archived forecasts. A fresh or live prediction cannot be verified with this delivery. |
| Revised target maturity | The archive uses 1,010 stock-date forecasts per 2023 run through October 20. Labels for the last origin mature October 27. A separately versioned raw-calendar evaluation for October 23–24 was unavailable. | All tables, charts and slides retain the published sample. Ten potential additional stock-days would belong to a separately identified result set. |
| Member 4 resume and direction metadata | The published Member 4 head and PR #2 still resolve to `a19484a`. A later verified revision for stale forecasts after resumed retraining and more specific direction-source labels was unavailable. | The dashboard reads the published files. It checks the training indicator and distinguishes a learned output, constant always-up, pooled training prior and ticker training prior using the run identity and saved values. Ambiguous records display an unavailable state. |
| Diagnostic exports | The corrected study provides usable test arrays for 36 runs. A genuine gate-only test export was unavailable. | All available test arrays were checked against their paired CSVs. Gate-only handling has fixture coverage until an authentic export is available. Future exports need their own compatibility check. |
| GitHub publication at the initial handover | The delivery was prepared on the local branch `feature/member-5-demo`. At that point, remote inspection verified the upstream heads and a dry run found no usable GitHub HTTPS credentials. | The review ZIP was available locally at handover. The team subsequently authorised branch publication. The [Member 5 branch](https://github.com/systemSpiderm/FinSense/tree/feature/member-5-demo) identifies the published revision. Pull requests and reviewer invitations are separate actions. |

The original datasets, sentiment outputs, model and evaluation code, and archived experiments match the upstream commit. This delivery used the existing fitted outputs throughout. [Member 3 PR](https://github.com/systemSpiderm/FinSense/pull/3) · [Member 4 PR](https://github.com/systemSpiderm/FinSense/pull/2) · [Upstream handover](phase5_handover.md)

## Proposed GitHub review

**Suggested commit title** — `feat(demo): add historical dashboard and course presentation`

**Suggested PR title** — `Member 5: historical dashboard, NVIDIA case study and course materials`

**Suggested PR description** — Adds an offline Streamlit dashboard for the corrected 2021–2023 test archive, matches forecast rows to optional attention and market gates, and illustrates headline eligibility with NVIDIA’s May 2023 earnings release. Includes the report, editable slides, rehearsal notes and 26 dashboard regression tests. All 74 repository tests pass. Please review the event timing, direction labels, portfolio comparisons and presenter assignments.

The proposed comparison base is `feature/member-4-evaluation` while the branch stack remains in place. Once its changes are integrated upstream, select the branch containing the same corrected archive. The four other project members are the intended reviewers.
