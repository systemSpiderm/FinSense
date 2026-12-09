# Member 4 edge-case corrections V2

## A. Repository and scope

The starting commit is `0c94af3ac5007c66ea8572cd29c7827d5f031985` on the existing `codex/member4-final-fixes` branch. The public Phase 4 branch pointed to the same commit at inspection. No new branch or PR is created. The protected historical baseline is `a19484a994b2dec789f04407c1edd7152e35a02c`.

This follow-up addresses [the four independently reproduced findings on PR #2](https://github.com/systemSpiderm/FinSense/pull/2#pullrequestreview-6259236472). Stage 0 reproduced all four findings using temporary archives, mocked producer calls and a reduced in-memory diagnostic loop. The complete supplementary specification was then read before implementation. Previously verified resume behavior and numerical forecasting definitions are retained.

Modified files:

- `src/run_robustness.py` validates study destinations and protocols, consumes verified objectives, and aggregates every diagnostic seed.
- `src/evaluation_artifacts.py` validates protocols and objective consistency, protects per-run publication paths, and defines diagnostic table handling.
- `src/summarize_robustness.py` protects its own outputs and publishes unavailable diagnostics without failing.
- `tests/test_member4_artifacts.py` retains the earlier regression assertions, with fixtures updated to carry an explicit joint objective and establish a valid protocol before testing failed continuation.

Added files:

- `src/evaluation_paths.py` provides bounded destination validation and safe publication operations.
- `tests/test_member4_edges.py` contains the new A–D regression coverage.
- `docs/member4_edge_case_fixes_v2.md` is this report.

No source dataset, historical CSV/NPZ, checkpoint exporter, baseline probability definition, Member 3 shared implementation or Member 5 Dashboard is modified. No dependency is added. After validation, the user explicitly authorized committing and pushing this follow-up. It is published on `codex/member4-final-fixes` and synchronized to `feature/member-4-evaluation` for review in the existing PR #2. No merge, rebase or PR retargeting is performed.

- [Phase 4 PR #2](https://github.com/systemSpiderm/FinSense/pull/2)
- [Corrective branch](https://github.com/systemSpiderm/FinSense/tree/codex/member4-final-fixes)

## B. Fix A — Study-owned destinations

The previous root-only check allowed an accepted fold/checkpoint directory to redirect writes through a child symbolic link. Destination validation now checks lexical containment, canonical root identity, traversal components, every existing child component, regular-file/directory type and hard-link counts. Protected archive checks use canonical paths for both sides and reject archive ancestors as study roots.

Existing regular study directories remain resumable. Existing unsafe links, including dangling links, are rejected without following, repairing or deleting them. All output descendants are inspected before the study or per-run producer begins. Specific destinations are revalidated before writing, replacing or unlinking protocol files, states, logs, checkpoints, metrics, histories, forecasts, arrays, receipts, summaries, figures, manifests and handovers. Producer output arguments point only to checked staging directories. Staged output trees are validated before publication.

The handover publisher writes into its authorized study directory. It does not copy a new handover into repository documentation outside that directory. Its default output now matches the runner's `runs/member4/robustness/`; historical reproduction documents and archives remain frozen.

Tests cover normal existing-file publication, normal resume through earlier regressions, fold/seed/checkpoint directory symlinks, file and sidecar symlinks, logs/metadata/status symlinks, dangling links, root aliases, traversal, hard-linked files, non-regular files and unsafe staged outputs. Tests use temporary protected sentinels only.

Filesystem limitation: this is bounded-path, single-writer validation with checks immediately before publication. It does not provide a kernel-level defense against a concurrent actor replacing filesystem objects between a check and an operation. Atomic replacement remains per file; completion receipts and markers define a completed generation.

## C. Fix B — Protocol continuity

`initialize_or_validate_study` runs before training, inference or new study completion markers.

- A new empty study establishes its protocol before producer work begins.
- An existing version-1 protocol must be a readable JSON object and exactly match the current input hashes and configuration.
- Known unversioned protocols from the earlier runner are accepted only when every other field matches; their stored bytes are not rewritten.
- Unsupported versions, malformed JSON, non-object metadata and input/configuration mismatches fail explicitly.
- Any existing files without a verified protocol make the study ambiguous. This includes checkpoints, training metrics, receipts, histories, predictions and initialization/completion markers. The runner rejects that directory and directs the operator to a fresh study directory.

The missing-protocol rule deliberately favors rejection for ambiguous partially initialized directories. It neither deletes checkpoints nor automatically retrains or recertifies old weights. It preserves the distinction between checkpoint-to-prediction identity and the study's training-to-data identity. Matching checkpoint/prediction receipts cannot replace a missing study protocol.

Rejected resume leaves prior files unchanged and executes neither training nor inference. A previously stored completion marker is not rewritten or reissued; the command fails before adopting a new study identity.

## D. Fix C — Verified training objectives

Neural direction provenance now starts with the checkpoint's actual saved training arguments. The supported tasks are `joint` and `volatility`. The checkpoint-backed task is compared with the requested configuration, optional checkpoint task metadata, saved summary training arguments, the summary's top-level task and any dataset task metadata. Unsupported, missing checkpoint-backed or contradictory definitions fail explicitly.

The per-run helper returns the verified task to scoring and records it in each prediction receipt. Manifest publication derives the expected task from the actual model configuration, validates the summary's training arguments and checks any checkpoint-bound receipt against the task and current training-summary digest. Editing only `metrics.task` cannot convert a fixed prior into a learned direction probability.

The established categories remain unchanged:

| Producer | Category |
| --- | --- |
| Always-up rule | `always_up` |
| Pooled training prevalence | `pooled_training_prior` |
| Per-stock training prevalence | `per_ticker_training_prior` |
| Joint-trained direction head | `learned_probability` |
| Volatility-only output using a fixed prior | `volatility_only_placeholder` |

Numerical probabilities and CSV columns are unchanged. This correction does not duplicate Member 3's feature-order, scaler or target-maturity validation. Legacy direct inference remains unchanged. A resumable neural study without the required checkpoint-backed objective is rejected explicitly; it is not silently assigned a task from editable metrics.

## E. Fix D — Complete and optional diagnostics

Diagnostic collection now occurs inside the seed loop. Every eligible completed test run contributes its own fold/model/seed/split/feature-policy identity. The table has deterministic ordering and rejects duplicate identities. Existing diagnostic fields are preserved, with explicit split and feature-policy columns for future studies.

`diagnostic_frame` always creates the expected column headers, even with no rows. Attention-only, gate-only, combined and absent sidecars are handled separately. Missing attention produces unavailable entropy; missing gates produce an unavailable gate mean. The demo manifest uses null for unavailable reference arrays instead of linking to a nonexistent sidecar.

The handover publisher reads valid header-only tables and reports `N/A` plus an explicit no-diagnostics statement. A missing or old blank summary is accepted as unavailable only when there are no sidecars in that study. Wrong columns, invalid values or identities, duplicate rows, inconsistent availability metadata, malformed NPZ data and an absent summary despite existing sidecars fail explicitly. Float32 entropy roundoff is tolerated within 1e-6 without changing reported numerical values.

New end-to-end tests use mocked producers across three folds and seeds 42 and 123, verify all eligible model/seed identities against the manifest, exercise mixed optional arrays, and publish a real handover for a study with no sidecars. Other tests cover corrupted diagnostics, Unicode row identities and float32 uniform attention. These scratch studies are regression fixtures, not new historical experiments.

## F. Integration and handover

### Member 3

Member 3 advanced beyond the earlier `70d284f` and `7aed05d` references. The final combination uses `90888a122a5bcc10d1d64613c1fe326597965853`, which adds verified raw-calendar identity handling. That implementation is preserved verbatim in an isolated source snapshot; this follow-up is overlaid only in the Member 4 source/test files. No branch merge is performed.

The runner continues to use its historical processed-calendar study definition. Feature policy and target-maturity policy remain distinct. This change does not add the ten raw-calendar observations to existing predictions and does not independently implement Member 3's calendar or exporter work.

### Member 5

Continue using the unchanged historical archive at `results/member4/review_v2/robustness/`. The reviewer's existing compatibility result for the historical catalog remains applicable because all protected artifacts remain identical. This round does not modify or require migration of the Dashboard, and it does not claim a new independent Dashboard test execution.

For future studies, paths remain repository-relative in manifests; optional array links can be null. The version-3 direction categories are unchanged. Consumers should require a matching study protocol, complete study/run markers and checkpoint-bound receipts. Diagnostic CSVs now include explicit split/feature-policy fields and remain readable when empty. Apply the same row mask or permutation to CSV rows and their array identities, including Unicode tickers.

Gate-only export is still deferred. Only consumer-side validation, aggregation and unavailable-state rendering are changed. Enabling a new producer-to-Dashboard export path still requires separate coordination with Members 3 and 5.

## G. Verification and delivery

| Validation | Passed | Failures / errors | Skipped / blocked |
| --- | ---: | ---: | ---: |
| Full Member 4 checkout | 150 | 0 | 0 |
| Full combined snapshot at Member 3 `90888a1` | 254 | 0 | 0 |
| New A–D cases, included in both full suites | 51 | 0 | 0 |
| Separate Member 2 unittest execution | 10 | 0 / 0 | 0 |

The separate Member 2 execution recorded 8 subtests and 0 failed subtests. Pytest parameterized cases are counted individually; no tests are blocked. Final full runs completed in 70.61 and 76.89 seconds respectively. The Member 2 command was `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src OMP_NUM_THREADS=1 /tmp/finsense-phase4-venv/bin/python -B` with a standard `unittest` discovery runner for `test_sentiment_extractor.py` and an instrumented result counter.

All 845 protected tracked files remain identical to `a19484a`. Their SHA-256 digests also match the isolated Member 3 snapshot after testing. The archive still contains 132 forecast CSVs, 72 diagnostic NPZs, 1,386 backtest scenarios and 1,010 rows in the 2023 full-model reference. The pooled and within-stock means remain 0.26398381 / -0.08696233, 0.28665850 / 0.01142040, 0.18242940 / -0.15951269, subject to rounding.

Delivery evidence is in the sibling `phase4-delivery/` folder: `member4-edge-v2-base-tests.xml`, `member4-edge-v2-combined-tests.xml`, `member4-edge-v2-validation.json` and the reviewable patches. The final patch covers seven files (four modified, three added), including this report. No generated study or checkpoint is included.

The final commands use the existing Python environment. The following full-suite command is run in the working checkout and again in the isolated Member 3 snapshot, with separate JUnit destinations:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
/tmp/finsense-phase4-venv/bin/python -B -m pytest -p no:cacheprovider -q tests/ \
--junitxml=/tmp/finsense-member4-edges-base.xml

# The combined snapshot uses --junitxml=/tmp/finsense-member4-edges-combined.xml.
```

Archive and staging checks:

```bash
git diff --check
git diff --exit-code a19484a -- data notebooks results \
  src/data_pipeline.py src/sentiment_extractor.py tests/test_sentiment_extractor.py
git diff --cached --quiet
git status --short --branch --untracked-files=all
```

No FinBERT job, full 54-fit study, nine-fit initial matrix or source-data generator is executed. Existing regression smoke tests remain in the suite; new study orchestration uses mocked producers. Scientific conclusions and historical metric values remain unchanged.

Recommended commit title:

```text
fix(evaluation): protect child paths and close study provenance edge cases
```

Suggested PR #2 update, not posted:

> The four follow-up edge cases have been fixed and pushed to PR #2. Output validation now covers nested and staged destinations while preserving normal resume. Existing weights cannot be resumed without their matching study protocol, and direction provenance is checked against the checkpoint-backed training objective. Diagnostics retain every eligible seed and model, and studies without sidecars publish readable summaries and a handover with explicit unavailable values. All historical data/results remain unchanged. All 150 local tests and 254 combined tests with Member 3 at `90888a1` pass; the exact validation evidence is recorded in this report. Gate-only export remains deferred, and Member 5 can continue using the verified historical archive.
