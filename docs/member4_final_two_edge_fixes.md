# Member 4 final two edge-case corrections

## Scope and repository state

Repository: `systemSpiderm/FinSense`; existing PR: https://github.com/systemSpiderm/FinSense/pull/2.

The inspected local and public Phase 4 starting commit is `11e1a788bac5655947cddb1f98d9cedb183b3f57`. Work remains on the existing `codex/member4-final-fixes` corrective branch, which was previously synchronized with `feature/member-4-evaluation`. The approved Member 3 integration reference is `90888a122a5bcc10d1d64613c1fe326597965853`; both remote heads were checked using SSH.

Only the two remaining review findings are addressed. Accepted protocol and direction-provenance corrections B and C are unchanged. No new branch or PR, model retraining, FinBERT execution, historical experiment generation, Member 3 source modification or Member 5 Phase B adapter is included. Gate-only production export remains deferred.

## Exact changed files

| File | Change |
| --- | --- |
| `src/evaluation_paths.py` | Add lexical output-root validation and reuse it in tree and destination guards. |
| `src/run_robustness.py` | Validate the original CLI output root before resolving it. |
| `src/evaluation_artifacts.py` | Cross-check empty summaries against test-sidecar files and manifest links. |
| `src/summarize_robustness.py` | Validate diagnostics before writing any report products. |
| `tests/test_member4_final_two_edges.py` | Add 13 targeted regression cases using temporary directories and mocked study producers. |
| `docs/member4_final_two_edge_fixes.md` | Record this implementation and validation report. |

Existing regression files, datasets and historical outputs are unchanged.

## Correction 1: dangling output-root symlink

`validate_output_root` examines the lexical path with `is_symlink()` before `resolve()` or the missing-path shortcut. Explicit root symlinks, including dangling links, are rejected. Existing non-directory roots are also rejected. Canonical ancestor aliases such as the operating system's `/tmp` mapping remain supported.

The CLI invokes this guard before directory creation, protocol writes, data loading, training, inference or completion publication. The existing shared tree and write-destination guards also invoke it, so direct callers cannot bypass root validation by relying on `exists()` returning false. Existing regular fresh-study directories and legitimate resumes remain supported; existing child-path, hard-link and archive protections remain active. This remains single-writer filesystem validation, not a defense against concurrent filesystem replacement.

Four CLI cases cover existing and dangling root links, with and without `--resume`. They assert zero data-loading/producer calls, no newly created target directory for dangling links, no protocol or completion marker, and unchanged existing target contents. Three additional cases exercise the shared guards directly. Earlier real-orchestration resume tests remain enabled.

## Correction 2: empty diagnostics inconsistent with linked artifacts

An absent, blank or header-only diagnostic summary now receives the same consistency check before it can be treated as unavailable:

1. Discover actual eligible test sidecars using the runner's existing test artifact naming convention.
2. Read test entries in an existing run manifest and include every non-null attention or gate link, including links whose files are missing.
3. Verify linked paths match their forecast sidecars, claimed arrays exist, optional arrays have valid values and shapes, and sidecar row identities align with the forecast CSV.
4. Reject missing linked artifacts, malformed manifests, corrupt arrays and malformed/misaligned forecasts with explicit errors.
5. Reject an empty summary that contradicts verified test artifacts and instruct the caller to restore or regenerate the summary before publishing.

The correction deliberately rejects inconsistent input rather than reconstructing or overwriting it. A genuinely diagnostic-free study continues to publish successfully. Validation-only arrays do not establish test diagnostics availability. Normal nonempty summaries retain their existing aggregation behavior. No CSV, NPZ, manifest or receipt schema changes are introduced, so Member 5 does not need an adapter for these corrections.

The handover publisher performs this check before producing plots, summary tables or the English handover. A rejected standalone publication preserves the prior accepted handover. The existing orchestration failure handling still controls failed-study status and successful completion publication.

## Regression evidence

Both critical reproductions fail against an isolated snapshot of the published `11e1a78` implementation, with the new tests overlaid: **2 failures, 0 collection errors**. The dangling link reaches the forbidden data-loading stub instead of rejecting the root; the 18-sidecar/header-only case publishes without raising. Both pass after correction.

The diagnostic reproduction executes real orchestration and publication with mocked producers across three folds and seeds **42 and 123**. It asserts exactly **18** linked test diagnostic runs, tests header-only/blank/missing summaries, removes and corrupts a linked NPZ, nulls manifest links while keeping actual sidecars, and then restores a valid nonempty summary and publishes successfully. Rejected publications leave the accepted handover bytes unchanged. Existing end-to-end regressions continue to test genuine no-sidecar publication, attention-only and gate-only arrays, and unavailable entropy for missing attention. Additional final cases cover malformed manifests, missing linked artifacts and validation-only arrays.

## Actual validation results

| Validation | Result |
| --- | ---: |
| Full current-branch pytest suite | 163 passed |
| Full combined suite with approved Member 3 `90888a1` | 267 passed |
| Separate focused regression run on the combined snapshot | 13 passed |
| All Member 4 pytest cases within each full suite | 137 passed |
| Separate Member 2 unittest execution | 10 passed |
| Published-code reproduction check | 2 expected failures, 0 errors |

The combined suite uses an isolated `git archive` of the exact approved Member 3 commit, overlaid only with the existing Member 4 corrective source/test layer and these two corrections. Member 3's dataset, training, inference and experiment-runner implementation remains that approved version. All 13 new cases also pass within both full suites. The ten unittest cases also appear in pytest discovery; they must not be added again to the full-suite totals. Test counts are local execution results and do not replace the reviewer's independently reported counts.

Execution environment: Python 3.12, the existing Phase 4 virtual environment, and single-threaded numerical libraries. Pytest runs use `-B -p no:cacheprovider`. Full-suite JUnit XML, focused-test XML, the published-code reproduction XML, source hashes and archive verification are retained in the local delivery folder.

## Archive integrity

All **845 protected tracked files** are byte-identical to `a19484a994b2dec789f04407c1edd7152e35a02c`, verified individually as well as by `git diff --exit-code`. They also match the isolated Member 3 integration snapshot. The protected paths are `data/`, `notebooks/`, `results/`, `src/data_pipeline.py`, `src/sentiment_extractor.py` and `tests/test_sentiment_extractor.py`.

The corrected historical archive remains at `results/member4/review_v2/robustness/`: **132 forecast CSVs, 72 diagnostic NPZ files**, with **1,010 observations** in the 2023 full-model seed-42 reference. No historical outputs were regenerated or changed. The combined protected-file name/content SHA-256 digest is `9dd2f0c1dd468bbafac9db085871e88b1caa9d8dd3e717cd1ec893637e923cd1`.

## Publication and review administration

This report was first provided before committing or pushing, as requested. The user subsequently authorized a local commit of these corrections. The public Phase 4 branch remains at `11e1a78`; this update has not been pushed. No PR comment, merge, rebase, retargeting or review dismissal has been performed.

Removal of other pending non-required review requests could not be completed: the browser automation connection repeatedly timed out, and the unauthenticated GitHub API returned HTTP 403 rate-limit errors. No successful reviewer-list change is claimed. The remaining administrative action is to remove the other pending reviewer requests from PR #2 while retaining Natalia's review and all existing review history.

Recommended commit message:

```text
fix(evaluation): reject dangling study roots and inconsistent empty diagnostics
```
