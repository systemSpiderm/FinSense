# Member 5 · Phase A completion report

This is the historical Phase A checkpoint. The [final completion record](member5_completion.md) documents the subsequent archive integration and presentation delivery.

The historical dashboard is ready for the course demonstration. The [operator guide](member5_dashboard.md) covers startup, controls, data provenance and a seven-page walkthrough.

## Repository

- Starting commit and current HEAD: `a19484a994b2dec789f04407c1edd7152e35a02c` on the existing local branch `feature/member-5-demo`.
- New working-tree files: `.streamlit/config.toml`, `app/archive.py`, `app/charts.py`, `app/views.py`, `tests/test_dashboard.py`, `docs/member5_dashboard.md` and this report.
- Revised files: `README.md` and the previously untracked `app/streamlit_app.py` prototype. The earlier standalone attention script and NVDA figure were set aside outside the checkout when the team introduced the Phase A boundary.
- Git status at handoff: one tracked README edit. The dashboard files, tests, documentation, theme and user-supplied implementation plan are untracked. The index is empty and there are no unmerged paths. The work is local and ready for review.
- The protected data, upstream implementations, existing tests, experiment outputs and upstream handover documents match the starting commit.

## Task checklist and demonstration readiness

| Stage | Completed work | Validation |
|---|---|---|
| 0 · Inspect | Checked the branch stack, requirements, archive and available environments. | Remote Phase 4 head matched the local starting commit. |
| 1 · Separate the app from training | Split UI routing, archive loading, chart encodings and page logic. The archive directory is configurable. | Resolved all 66 test identities and the manifest’s 2023 full-model reference. |
| 2 · Validate the historical inputs | Joined market and sentiment by stock and date. Validated test periods, required columns, units and run identities. | Read 7,230 unique panel rows, eight study tables and 76,450 forecast rows across 66 CSVs. Recomputed RMSE and MAE from every test file for comparison with the corresponding archived metrics. |
| 3 · Implement the pages | Overview, market and sentiment, forecasts, evaluation, ablations and portfolio show genuine archived data. Model diagnostics displays its integration status. | Verified stock/date/model/seed changes, missing fields, empty selections, negative R², transaction cost changes and optional-file handling. |
| 4 · Check the presentation | Documented news timing, five-session targets, direction performance, limitations of pooled scores, exposure and delayed execution. | Checked the reference-scenario portfolio ranking and the pooled/within-stock conclusions against the corrected tables. |
| 5 · Test and stop | Ran the dashboard suite and the full compatible project suite, checked protected paths, and tested a real browser. | 22 dashboard tests and 48 pre-existing tests passed. |

**Available controls.** The market view offers stock, trading-date range, market series and sentiment channels. Forecasts offer test period, model, seed, stock and forecast origin. Evaluation offers seed summaries and individual runs. Ablations compare four archived changes against the full model. Portfolio controls cover run, strategy, cost and chart measure. A daily path is available at 10 bps for seed 42 and deterministic controls. Other supported scenarios display their saved summary.

**Historical sources.** The dashboard resolves forecast identity through the corrected demo and run manifests in `results/member4/review_v2/robustness/`. The 2023 reference has 1,010 stock-date observations through the October 20 forecast origin. The portfolio page uses 1,386 archived scenarios and the corresponding 48,440 daily equity rows. The market and sentiment page uses the processed CSVs from Members 1 and 2, including the strictly-later-session eligible headline count.

**Presentation limits.** Phase A uses historical replay. An ambiguous direction output has an unavailable state. Volatility-only and deterministic runs still display their volatility forecasts. The interpretability page is an interface placeholder with explanatory text. Synthetic data appear only in automated tests. Checkpoint-based inference and final diagnostic alignment remain pending.

## Execution and test record

From the repository root, the server's existing dashboard environment can launch the app with:

```bash
/data/share/miniconda3/envs/fairness/bin/python -m streamlit run app/streamlit_app.py
```

For the preview we used loopback address `127.0.0.1` and port `18505`. The Streamlit health endpoint returned HTTP 200. Chromium rendered the overview and its chart at 1,320 × 850 and 390 × 844, with no horizontal page overflow. An independent startup test denied outbound socket connections and access to checkpoint and NPZ files, exercised every page, and confirmed that neither PyTorch nor Transformers was imported.

| Command | Final result |
|---|---|
| `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /data/share/miniconda3/envs/fairness/bin/python -m pytest -p no:capture -q tests/test_dashboard.py` | 22 passed in 4.09 s |
| `/data/huziyuan/.conda/envs/train_env/bin/python -m pytest -q` | 70 passed in 13.55 s |
| `git diff --check`, protected-file comparison against `a19484a`, and `git ls-files -u` | Clean whitespace check, zero protected-path differences, zero unmerged paths |

The default pytest capture plugin in this server's `fairness` environment crashed while importing its native readline module before collecting tests. The dashboard-specific command above bypasses that plugin. Two early UI tests selected the wrong radio control by position. They now select by label. Final test failures: 0. Blocked Phase A tests: 0. The project’s existing temporary smoke tests ran as part of pytest. The extended experiments and FinBERT extraction were never launched.

## Required team handoff

Please obtain both members’ confirmation that their remaining fixes have passed their tests, together with the exact final commit hashes and recommended integration branch.

- **Member 3** should provide the final feature-order/scaler validation and checkpoint compatibility requirements, plus the versioned raw-calendar target-maturity policy.
- **Member 4** should provide the verified resume/prediction-reuse behavior and the updated manifest schema for learned probabilities, pooled or stock-specific priors and fixed controls.
- **Both members** should confirm optional attention/gate field names, array layout, missing-array semantics and identity alignment before final diagnostic integration. Any expanded test period needs its own approved archive.

Phase A is complete. Phase B remains blocked pending confirmation from Members 3 and 4 and explicit authorization from the user.
