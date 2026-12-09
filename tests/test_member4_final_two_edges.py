"""Targeted final regressions use temporary studies and mocked producers only."""
import json
from pathlib import Path

import pandas as pd
import pytest

from evaluation_artifacts import diagnostic_frame, read_diagnostic_summary
import evaluation_paths
from evaluation_paths import validate_output_tree, validate_write_destination


@pytest.mark.parametrize('resume', [False, True])
@pytest.mark.parametrize('dangling', [False, True])
def test_output_root_symlink_is_rejected_before_any_study_work(monkeypatch, tmp_path, resume, dangling):
    import run_robustness as runner
    target = tmp_path/'target'
    if not dangling:
        target.mkdir()
        (target/'sentinel').write_bytes(b'unchanged')
    root = tmp_path/'linked-study'
    root.symlink_to(target, target_is_directory=True)
    calls = []
    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        pytest.fail('No data loading or producer may run for an unsafe output root')
    monkeypatch.setattr(runner, 'load_panel', forbidden)
    monkeypatch.setattr(runner.train, 'main', forbidden)
    monkeypatch.setattr(runner.inference, 'main', forbidden)
    arguments = ['--out-dir', str(root)] + (['--resume'] if resume else [])
    with pytest.raises(ValueError, match='symbolic-link output root'):
        runner.main(arguments)
    assert calls == []
    assert root.is_symlink()
    assert target.exists() != dangling
    if not dangling:
        assert list(target.iterdir()) == [target/'sentinel']
        assert (target/'sentinel').read_bytes() == b'unchanged'
    assert not (target/'study_status.json').exists()
    assert not (target/'protocol.json').exists()


@pytest.mark.parametrize('guard', ['root', 'tree', 'destination'])
def test_shared_path_guards_reject_dangling_root(tmp_path, guard):
    root = tmp_path/'link'
    target = tmp_path/'absent'
    root.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match='symbolic-link output root'):
        if guard == 'root':
            evaluation_paths.validate_output_root(root)
        elif guard == 'tree':
            validate_output_tree(root)
        else:
            validate_write_destination(root/'protocol.json', root)
    assert not target.exists()


def test_header_only_18_sidecar_reproduction_and_missing_or_corrupt_links(monkeypatch, tmp_path):
    import test_member4_edges as existing
    from summarize_robustness import summarize
    # Real orchestration and publication, with mocked producers, three folds and two seeds.
    existing.test_d_real_orchestration_preserves_all_seeds_and_publishes_optional_diagnostics(
        monkeypatch, tmp_path, all_missing=False)
    out = tmp_path/'multi-seed'
    summary = out/'attention_diagnostics.csv'
    original_summary = summary.read_bytes()
    frame = pd.read_csv(summary)
    assert len(frame) == 18
    assert set(frame.seed) == {42, 123}
    manifest_path = out/'run_manifest.json'
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    linked = [run for run in manifest['runs'] if run['split'] == 'test'
              and (run['attention_arrays'] or run['gate_arrays'])]
    assert len(linked) == 18
    handover = out/'phase5_handover.md'
    accepted_handover = handover.read_bytes()
    assert b'No optional attention or gate artifacts' not in accepted_handover
    # Missing, blank and header-only summaries must all reject before report writes.
    for kind in ['headers', 'blank', 'missing']:
        diagnostic_frame([]).to_csv(summary, index=False)
        if kind == 'blank':
            summary.write_text('\n')
        elif kind == 'missing':
            summary.unlink()
        with pytest.raises(ValueError, match='contradicts verified test diagnostic artifacts'):
            summarize(out)
        assert handover.read_bytes() == accepted_handover
    diagnostic_frame([]).to_csv(summary, index=False)
    root = Path(existing.__file__).resolve().parents[1]
    record = linked[0]
    sidecar = (root/(record['attention_arrays'] or record['gate_arrays'])).resolve()
    saved_arrays = sidecar.read_bytes()
    for corruption in ['missing', 'corrupt']:
        if corruption == 'missing':
            sidecar.unlink()
        else:
            sidecar.write_bytes(b'not an npz archive')
        with pytest.raises(ValueError, match='Missing linked test diagnostic|Malformed test diagnostic'):
            summarize(out)
        assert handover.read_bytes() == accepted_handover
        sidecar.write_bytes(saved_arrays)
    # Disk artifacts still prevent false absence if their manifest links are stale/null.
    for run in manifest['runs']:
        run['attention_arrays'] = run['gate_arrays'] = None
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='contradicts verified test diagnostic artifacts'):
        read_diagnostic_summary(summary)
    manifest_path.write_bytes(manifest_bytes)
    summary.write_bytes(original_summary)
    summarize(out)
    assert b'No optional attention or gate artifacts' not in handover.read_bytes()
    assert set(pd.read_csv(summary).seed) == {42, 123}


def test_validation_only_sidecars_do_not_imply_missing_test_diagnostics(tmp_path):
    # Optional validation arrays do not establish test diagnostics availability.
    (tmp_path/'pred_full_seed42_val_attention.npz').write_bytes(b'not a test artifact')
    path = tmp_path/'attention_diagnostics.csv'
    diagnostic_frame([]).to_csv(path, index=False)
    (tmp_path/'run_manifest.json').write_text(json.dumps({'format_version': 3, 'runs': [
        {'split': 'val', 'attention_arrays': 'unused_validation_array.npz'},
        {'split': 'test', 'attention_arrays': None, 'gate_arrays': None}]}))
    assert read_diagnostic_summary(path).empty


@pytest.mark.parametrize('kind', ['missing_link', 'malformed_json', 'invalid_runs', 'wrong_forecast_link'])
def test_empty_summary_cannot_hide_invalid_manifest_or_missing_link(tmp_path, kind):
    path = tmp_path/'attention_diagnostics.csv'
    diagnostic_frame([]).to_csv(path, index=False)
    forecast = tmp_path/'pred_full_seed42_test.csv'
    manifest = {'format_version': 3, 'runs': [{'split': 'test', 'forecasts': str(forecast),
        'attention_arrays': str(forecast.with_name(forecast.stem+'_attention.npz')),
        'gate_arrays': None}]}
    expected = 'Missing linked test diagnostic artifact'
    if kind == 'malformed_json':
        text = '{broken'
        expected = 'invalid run manifest'
    else:
        if kind == 'invalid_runs':
            manifest['runs'] = None
            expected = 'invalid run manifest'
        elif kind == 'wrong_forecast_link':
            manifest['runs'][0]['attention_arrays'] = str(tmp_path/'other.npz')
            expected = 'invalid run manifest'
        text = json.dumps(manifest)
    (tmp_path/'run_manifest.json').write_text(text)
    with pytest.raises(ValueError, match=expected):
        read_diagnostic_summary(path)
