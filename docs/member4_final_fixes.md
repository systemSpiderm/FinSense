# Member 4 final corrective follow-up

## Work checklist

- [x] Inspect the reviewed repository, current remote branches and Member 3 PR #4.
- [x] R05: checkpoint-bound resume artifacts and isolated regeneration tests.
- [x] R06: direction-probability provenance and metadata-only tests.
- [x] Integration: optional explanation consumers and Member 3/5 compatibility.
- [x] Validate against both the reviewed base and Member 3's corrective code.
- [x] Verify preservation of every tracked historical data/result artifact.
- [x] Complete the implementation report and proposed PR update.

## Repository inspection and scope

The starting commit is `a19484a994b2dec789f04407c1edd7152e35a02c`. The working tree was clean on `feature/member-4-evaluation`. Changes are isolated on `codex/member4-final-fixes` in the existing checkout. At inspection, remote Phase 4 pointed at `a19484a`; Member 3 PR #4 pointed at `70d284f6658d9cffbf227e940186f5c5c0b2d104` on `fix/member3-integration`, based on the same Phase 4 commit.

The user authorized completing the targeted follow-up after receiving the Stage 0 assessment and proposed tasks. This implementation preserves the shared dataset, checkpoint-validation and target-maturity changes owned by Member 3. The planned changes are limited to the robustness runner, evaluation artifact/provenance helpers, regression tests and this English report. No experimental archive or dashboard manifest will be rewritten. No full experiment suite or FinBERT job is needed.

The two confirmed defects are reuse of old predictions after retraining in resume mode and the always-up baseline's incorrect `training_prior` manifest label. The current diagnostics also assume every NPZ contains attention. This consumer assumption can be removed without enabling a new export format.

## A. Repository status

Modified files:

- `src/run_robustness.py` integrates safe per-run generation, accurate manifest metadata, optional explanation diagnostics and a protected output location.
- `src/evaluation_baselines.py` classifies direction probability producers and attaches descriptive DataFrame attributes without changing CSV columns or values.

Added files:

- `src/evaluation_artifacts.py` contains staged publication, checkpoint/summary consistency checks, SHA-256 receipts, artifact validation and run-state markers.
- `tests/test_member4_artifacts.py` covers resume, failures, missing or changed artifacts, archive protection, a real untrained checkpoint, and mocked robustness orchestration.
- `tests/test_member4_provenance.py` covers producer categories, unchanged numerical predictions, manifest identities and optional explanation consumers.
- `docs/member4_final_fixes.md` is this implementation and integration report.

The follow-up is based on `a19484a`. After local validation, the user explicitly authorized committing and pushing these fixes. The publication branches are `codex/member4-final-fixes` and `feature/member-4-evaluation`, so the existing PR #2 includes the follow-up. No merge or PR retargeting is performed. No new dependency is introduced.

- [Fix branch](https://github.com/systemSpiderm/FinSense/tree/codex/member4-final-fixes)
- [Existing Phase 4 PR #2](https://github.com/systemSpiderm/FinSense/pull/2)

## B. R05 — Resume consistency

### Failure mechanism and correction

The reviewed runner could retrain a model when its checkpoint or metrics JSON was missing, then reuse an older prediction CSV merely because that file existed. Identical forecast keys did not prove association with the new weights.

The runner now calls `ensure_neural_run` for each model/seed/fold. A new training operation invalidates receipts for both validation and test before training begins. Training writes into an isolated directory. The checkpoint, metrics and optional history are published only after the call succeeds and the checkpoint's serialized model name, configuration, dataset metadata and training arguments match the training summary. These checks associate the two artifacts; Member 3 continues to own ordered-feature and scaler validation inside inference.

Every inference operation also uses a fresh temporary directory. Its complete CSV and optional NPZ are validated before replacing published files. A producer that emits no explanations removes the old optional sidecar. A producer that changes the available explanation keys replaces the entire sidecar.

### Reuse and provenance

A split is reusable only when all of the following hold:

- Resume was requested and no retraining occurred.
- The checkpoint and training summary describe the same producer and match the requested training arguments.
- A complete version-1 provenance receipt exists for that split.
- Its identity matches the checkpoint digest, training-summary digest, model configuration, seed, fold/study protocol, implementation digests, feature policy, target-maturity policy and split.
- Its stored CSV and optional-sidecar SHA-256 digests match the current files, including the recorded absence of an optional sidecar.
- Forecast keys, finite numerical values and explanation shapes/row identities pass validation again.

An existing checkpoint with consistent metadata can be reused while unverified predictions are regenerated. Missing receipts do not authorize inference reuse. A checkpoint/summary disagreement fails explicitly. Checkpoint or summary changes detected during inference or before run completion also fail explicitly.

Missing checkpoint/metrics or an interrupted training phase causes staged retraining. A missing or changed split artifact refreshes that split without unnecessary retraining. A modified checkpoint forces fresh validation and test inference even when forecast keys are identical.

### Failure handling

`<tag>_run_status.json` records `running`, `failed` or `complete` and the current phase. Split receipts are written atomically after successful artifact publication. Failed staged generation preserves prior published files, removes reuse authority for the affected outputs, and never marks the run complete. A partially published training generation is retrained on recovery.

At study level, `study_status.json` remains incomplete until aggregation and manifest publication finish. Existing completion manifests are removed before continuation and on failure, so an unsuccessful continuation cannot expose a stale success manifest. Consumers of new studies should require a complete study marker and, for neural artifacts, complete run markers and matching receipts.

Publication uses atomic replacement for each file and writes the receipt last. It is not a multi-file filesystem transaction. One runner process per output directory is expected; state markers and receipts define completion.

### Output and archive protection

The robustness runner's default output is now `runs/member4/robustness/`, with checkpoints inside that run directory. A custom `--out-dir` is supported. The robustness runner and its manifest publisher reject writes to `results/` itself or anywhere under `results/member4/`, including both historical archive versions. These protections are scoped to this runner; existing historical reproduction tools are retained unchanged.

The historical archives remain read-only inputs for this follow-up. Their existing commands describe their historical implementation. For future regeneration with the revised runner, use a distinct directory, for example:

```bash
# Reference commands only; the full study was not executed in this follow-up.
python src/run_robustness.py --out-dir runs/member4/future-study
python src/run_robustness.py --out-dir runs/member4/future-study --resume
```

## C. R06 — Direction probability provenance

The old version-2 archive uses a coarse `direction_source` field. In particular, its always-up baseline is labeled `training_prior` even though its probability is always one. Its prior label also does not distinguish pooled from per-stock priors.

Future version-3 manifests add an explicit `direction_provenance` field and `direction_provenance_version = 1`.

| Robustness configuration | New `direction_provenance` | Numerical direction output |
| --- | --- | --- |
| `always_up_historical_vol` | `always_up` | Exactly 1.0 |
| `train_prior_mean` | `pooled_training_prior` | Pooled training-period up-rate |
| `ridge_vol_history` | `pooled_training_prior` | The same pooled training-period up-rate |
| `train_ticker_mean` | `per_ticker_training_prior` | Training-period up-rate for the row's ticker |
| `mlp`, `full`, `no_attention`, `no_decay`, `market_only`, with joint training | `learned_probability` | Trained direction-head probability |
| `volatility_only` | `volatility_only_placeholder` | Pooled training up-rate; the direction head is untrained |

Neural provenance is derived from the actual model and training objective in its metrics JSON. Unknown producers/objectives, contradictory direction-training flags and mismatched model architectures fail explicitly. The deterministic baseline's probabilities are checked before it receives an always-up label. Single-seed summaries use JSON `null` for unavailable seed standard deviation.

The coarse `direction_source` field is retained as `model` or `training_prior` where those values remain accurate; the deterministic baseline is corrected to `always_up`. The precise five-way classification is carried by the new field. Forecast CSV columns and numerical probabilities are unchanged. Baseline DataFrame attributes provide metadata without adding numerical columns.

No historical manifest has been updated. The version-3 interface is implemented and tested for future outputs. Member 5 should confirm the version-3 field names and the deterministic coarse-label correction before the Dashboard adopts newly generated version-3 metadata. For the existing historical Dashboard, use the configuration mapping above to interpret the unchanged version-2 manifest; its old always-up label must not be displayed as an estimated prior.

## D. Validation

The final validation results are:

| Validation | Passed | Failed / errors | Skipped / blocked |
| --- | ---: | ---: | ---: |
| Full suite on the Phase 4 base plus this patch | 99 | 0 | 0 |
| Full suite on Member 3 PR #4 plus this patch | 160 | 0 | 0 |
| New resume/checkpoint/artifact regressions, included above | 29 | 0 | 0 |
| New provenance/optional-explanation regressions, included above | 22 | 0 | 0 |

The combined check was performed in an isolated `git archive` snapshot of `70d284f`, overlaid with the five changed/added Python files. The current checkout was not merged, rebased or switched to Member 3's branch. The final full suites completed in 62.51 seconds and 70.96 seconds respectively in this environment.

Exact final test command, executed once in the working checkout and once in the isolated Member 3 snapshot, with separate XML destinations:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
/tmp/finsense-phase4-venv/bin/python -B -m pytest -p no:cacheprovider -q \
--junitxml=/tmp/finsense-member4-final-tests.xml

# In the isolated Member 3 snapshot, the same command used this XML destination:
# --junitxml=/tmp/finsense-member4-pr4-integration-tests.xml
```

Focused stage checks used the same interpreter/environment with `tests/test_member4_artifacts.py` and `tests/test_member4_provenance.py` as the pytest targets. The final resume suite passed 29 tests; the provenance suite passed 22 tests as part of both final full runs.

Repository integrity checks passed:

```bash
git diff --check
git diff --exit-code a19484a -- data notebooks results \
  src/data_pipeline.py src/sentiment_extractor.py tests/test_sentiment_extractor.py
git diff --name-only a19484a -- src/dataset.py src/train.py src/inference.py \
  src/run_experiments.py tests/test_inference.py docs/member3_models.md
git status --short --branch --untracked-files=all
```

All 845 tracked files in the protected data/notebook/result and Member 1/2 paths are unchanged. Their SHA-256 digests also match the untouched files in the Member 3 integration snapshot after its tests. The patch changes six files: two existing Python files and four new helper/test/report files. No checkpoint, dataset, cache or experimental output is added to the patch.

Persistent copies of both JUnit reports, a SHA-256 validation record and a reviewable patch are supplied in the sibling `phase4-delivery/` folder. All new destructive-path tests operate in temporary directories. The real-checkpoint test creates an untrained tiny MLP, performs inference, changes a serialized head bias and verifies inference refresh. It performs no optimization. The entrypoint test mocks six training calls across three periods and verifies that resume reuses them and that a missing checkpoint refreshes only the affected model's two splits. Existing single-batch training smoke tests remain part of the regression suite.

The 54-run robustness study, the nine-fit initial matrix, FinBERT and source-data generation were not rerun. No new scientific experiment result is produced.

## E. Integration

### Member 3

This change does not modify `dataset.py`, `inference.py`, `train.py`, `run_experiments.py`, Member 3's tests or Member 3 documentation. An isolated source snapshot of PR #4 at `70d284f` is used to validate these fixes together with the shared-code corrections. There are no overlapping changed files between the two patches. No branch merge is necessary for that validation.

The resume identity and future manifests store `feature_policy` and `maturity_policy` independently. Missing maturity metadata means `processed_v1`. The robustness runner continues to use the existing processed-calendar study definition. It does not add or select `raw_calendar_v2` independently of Member 3.

The ten recovered observations do not require repeating the verified study for the historical presentation. Keep the existing archive as the presentation source. Any raw-calendar sensitivity evaluation should be a separately authorized and versioned study, with matching labels, evaluation and trading calendars. It is outside this software follow-up.

### Member 5 and optional explanations

Continue developing the historical Dashboard from `results/member4/review_v2/robustness/` and its existing handover. No current numerical interface or historical artifact has changed. New-run consumers should use the explicit provenance field and check completion markers and receipts.

The Phase 4 consumer now accepts no sidecar, attention-only, gate-only, and combined sidecars, using the existing NPZ keys and filenames. Missing attention produces unavailable entropy rather than a fabricated attention value. Gate summaries are independent of attention. A gate-only manifest entry has a gate link and a null attention link. The inference exporter is unchanged: gate-only export remains deferred until Members 3 and 5 agree on consumer support. Historical attention/gate arrays must retain their stored row ordering when the CSV is filtered or reordered.

No live forecasting capability or trading superiority is inferred from historical files. The independently verified pooled R² values remain approximately 0.26398, 0.28666 and 0.18243; within-stock R² remains approximately -0.08696, 0.01142 and -0.15951. The conclusions about direction forecasting and inconsistent sentiment/architecture gains remain unchanged.

### Recommended commit

Title:

```text
fix(evaluation): bind resume artifacts to checkpoints and classify direction provenance
```

Description:

```text
Invalidate both inference splits after retraining and require checkpoint/configuration,
file-digest and row-alignment evidence before artifact reuse. Stage training and
inference publication, remove stale optional sidecars, and mark incomplete studies.

Describe deterministic rules, pooled/per-stock priors, learned probabilities and
volatility-only placeholders explicitly in future manifests. Preserve the verified
historical archive and support optional attention/gate consumption without changing
the inference export schema.
```

### Suggested review reply

This is a draft for the user to send; it has not been posted automatically.

> The two remaining Member 4 fixes have been implemented and pushed to GitHub. Resume now associates predictions and optional explanations with the actual checkpoint and run configuration, forces both splits to regenerate after retraining, and rejects mismatched or incomplete artifacts. Future manifests distinguish deterministic always-up output, pooled/per-stock priors, learned probabilities and volatility-only placeholders. The Phase 4 reader also handles attention and gate independently, while gate-only export remains deferred. Historical datasets, Member 2 deliverables and all verified result archives are unchanged. No full experiment rerun was needed. All 99 tests pass on the Phase 4 base, and all 160 tests pass when combined with Member 3 PR #4. The shared-code integration and final test results are documented in this report. Member 5 should confirm the proposed version-3 metadata interface before Dashboard adoption; the existing historical Dashboard can continue using review_v2.
