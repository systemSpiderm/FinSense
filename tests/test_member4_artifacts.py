"""Resume regression tests use synthetic checkpoints and isolated artifacts only."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation_artifacts import (ensure_neural_run, receipt_path, sidecar_path,
                                  validate_artifacts)


@pytest.fixture
def run(tmp_path):
    class SyntheticRun:
        tag = 'full_seed42'
        folder = tmp_path/'fold'
        checkpoint = tmp_path/'checkpoints'/'full_seed42.pt'
        expected = dict(model='finsense_vol', seed=42, feature_policy='eligible_news_v2', task='joint')
        keys = {split: pd.DataFrame(dict(date=pd.to_datetime([day, day]), ticker=['A', 'B']))
                for split, day in [('val', '2020-01-02'), ('test', '2021-01-04')]}
        calls = []
        generation = 0
        arrays = {'attention', 'gate'}
        fail_training = False
        fail_split = None
        bad_arrays = False

        @staticmethod
        def argument(args, flag):
            return args[len(args)-1-list(reversed(args)).index(flag)+1]

        def training(self, args):
            self.calls.append('train')
            self.generation += 1
            out = Path(self.argument(args, '--out-dir'))
            checkpoint = Path(self.argument(args, '--ckpt-dir'))/(self.tag+'.pt')
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(str(self.generation).encode())
            if self.fail_training:
                raise RuntimeError('synthetic training failure')
            metadata = dict(model=self.expected['model'], train_args=self.expected,
                            dataset=dict(feature_policy='eligible_news_v2'),
                            config=dict(seq_len=2), best_epoch=1)
            (out/(self.tag+'_metrics.json')).write_text(json.dumps(metadata))

        def inference(self, args):
            split = self.argument(args, '--split')
            self.calls.append(split)
            path = Path(self.argument(args, '--out'))
            value = float(Path(self.argument(args, '--ckpt')).read_bytes())/100
            frame = self.keys[split].assign(trend_prob=0.6, trend_pred=1, vol_pred=value,
                                           next_return=0.01, trend_true=[0, 1], vol_true=[0.2, 0.3])
            frame.to_csv(path, index=False)
            if self.arrays:
                values = dict(dates=frame.date.to_numpy(), tickers=frame.ticker.to_numpy())
                if 'attention' in self.arrays:
                    values['attention'] = np.full((2, 2), 0.5)
                if 'gate' in self.arrays:
                    values['gate'] = np.full((2, 2, 3), 0.4)
                if self.bad_arrays:
                    values['dates'] = values['dates'][::-1] + np.timedelta64(1, 'D')
                np.savez_compressed(sidecar_path(path), **values)
            if split == self.fail_split:
                raise RuntimeError('synthetic inference failure')

        def execute(self, resume=True, context=None):
            return ensure_neural_run(folder=self.folder, checkpoint=self.checkpoint, tag=self.tag,
                command=[], expected_args=self.expected, expected_keys=self.keys,
                context=context or dict(fold='test_2021', implementation='fixture_v1'),
                resume=resume, train_fn=self.training, inference_fn=self.inference,
                checkpoint_payload_fn=lambda path: dict(model_name=self.expected['model'],
                    train_args=self.expected, config=dict(seq_len=2),
                    meta=dict(feature_policy='eligible_news_v2')))

        def forecast(self, split):
            return self.folder/f'pred_{self.tag}_{split}.csv'

        def state(self):
            return json.loads((self.folder/(self.tag+'_run_status.json')).read_text())

    return SyntheticRun()


@pytest.mark.parametrize('missing', ['checkpoint', 'metrics'])
def test_retraining_regenerates_both_splits_despite_existing_forecasts(run, missing):
    """R05-A/B: existing keys and CSVs cannot mask a new training generation."""
    run.execute()
    (run.checkpoint if missing == 'checkpoint' else run.folder/(run.tag+'_metrics.json')).unlink()
    run.calls.clear()
    _, frames = run.execute()
    assert run.calls == ['train', 'val', 'test']
    for split in ['val', 'test']:
        np.testing.assert_allclose(frames[split].vol_pred, 0.02)
    assert run.state()['status'] == 'complete'


def test_verified_complete_run_is_reused_without_training_or_inference(run):
    """R05-C: unchanged weights, configuration, files and keys are reusable."""
    run.execute()
    run.calls.clear()
    run.execute()
    assert run.calls == []


@pytest.mark.parametrize('missing', ['forecast', 'sidecar', 'receipt'])
def test_missing_split_artifact_regenerates_inference_without_training(run, missing):
    """R05-D: a missing artifact affects its own split, not model training."""
    run.execute()
    path = run.forecast('test')
    {'forecast': path, 'sidecar': sidecar_path(path), 'receipt': receipt_path(path)}[missing].unlink()
    run.calls.clear()
    run.execute()
    assert run.calls == ['test']


def test_stale_optional_sidecar_is_removed_when_new_generation_has_no_arrays(run):
    """R05-E: an old sidecar cannot survive a producer without explanations."""
    run.execute()
    run.arrays = set()
    run.execute(resume=False)
    for split in ['val', 'test']:
        forecast = run.forecast(split)
        assert not sidecar_path(forecast).exists()
        assert json.loads(receipt_path(forecast).read_text())['artifacts']['sidecar_sha256'] is None


def test_changed_checkpoint_for_same_forecast_keys_invalidates_both_receipts(run):
    """R05-F: identical evaluation keys do not establish checkpoint identity."""
    run.execute()
    run.checkpoint.write_bytes(b'99')
    run.calls.clear()
    _, frames = run.execute()
    assert run.calls == ['val', 'test']
    np.testing.assert_allclose(frames['test'].vol_pred, 0.99)


def test_unverified_legacy_predictions_are_regenerated_without_training(run):
    run.execute()
    for split in ['val', 'test']:
        receipt_path(run.forecast(split)).unlink()
    run.calls.clear()
    run.execute()
    assert run.calls == ['val', 'test']


@pytest.mark.parametrize('split', ['val', 'test'])
def test_failed_inference_preserves_prior_file_and_cannot_mark_run_complete(run, split):
    """R05-G: failed staged writes cannot publish a mixed completed run."""
    run.execute()
    previous = run.forecast(split).read_bytes()
    run.checkpoint.write_bytes(b'99')
    run.fail_split = split
    with pytest.raises(RuntimeError, match='inference failure'):
        run.execute()
    assert run.state()['status'] == 'failed'
    assert run.forecast(split).read_bytes() == previous
    assert not receipt_path(run.forecast(split)).exists()
    run.fail_split = None
    run.calls.clear()
    run.execute()
    assert 'train' not in run.calls
    assert run.state()['status'] == 'complete'


def test_failed_training_invalidates_receipts_and_recovery_retrains(run):
    run.execute()
    previous_checkpoint = run.checkpoint.read_bytes()
    run.fail_training = True
    with pytest.raises(RuntimeError, match='training failure'):
        run.execute(resume=False)
    assert run.state() == dict(status='failed', phase='training', tag=run.tag)
    assert run.checkpoint.read_bytes() == previous_checkpoint
    assert all(not receipt_path(run.forecast(split)).exists() for split in ['val', 'test'])
    run.fail_training = False
    run.calls.clear()
    run.execute()
    assert run.calls == ['train', 'val', 'test']


@pytest.mark.parametrize('artifact', ['forecast', 'sidecar', 'metadata'])
def test_changed_artifact_hash_invalidates_reuse(run, artifact):
    run.execute()
    target = run.forecast('test')
    if artifact == 'forecast':
        frame = pd.read_csv(target)
        frame['vol_pred'] = 0.9
        frame.to_csv(target, index=False)
    elif artifact == 'sidecar':
        sidecar_path(target).write_bytes(b'corrupted array archive')
    else:
        path = run.folder/(run.tag+'_metrics.json')
        saved = json.loads(path.read_text())
        saved['best_epoch'] = 2
        path.write_text(json.dumps(saved))
    run.calls.clear()
    run.execute()
    assert run.calls == (['val', 'test'] if artifact == 'metadata' else ['test'])


def test_inference_implementation_change_invalidates_receipts(run):
    run.execute()
    run.calls.clear()
    run.execute(context=dict(fold='test_2021', implementation='fixture_v2'))
    assert run.calls == ['val', 'test']


@pytest.mark.parametrize('arrays', [set(), {'attention'}, {'gate'}, {'attention', 'gate'}])
def test_optional_explanation_combinations_keep_existing_npz_schema(run, arrays):
    run.arrays = arrays
    run.execute()
    run.calls.clear()
    run.execute()
    assert run.calls == []


def test_misaligned_explanations_fail_before_publication(run):
    run.bad_arrays = True
    with pytest.raises(ValueError, match='not aligned'):
        run.execute()
    assert run.state()['status'] == 'failed'
    assert not run.forecast('val').exists()


def test_configuration_mismatch_fails_explicitly(run):
    run.execute()
    run.expected = dict(run.expected, seed=123)
    with pytest.raises(ValueError, match='training arguments differ'):
        run.execute()
    assert run.state()['status'] == 'failed'


def test_published_archive_guard_rejects_before_loading_data(monkeypatch, tmp_path):
    import run_robustness as runner

    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    monkeypatch.setattr(runner, 'load_panel', lambda *a, **k: pytest.fail('must reject before reading data'))
    with pytest.raises(ValueError, match='read-only'):
        runner.main(['--out-dir', str(tmp_path/'results/member4/review_v2/robustness')])


def test_failed_study_removes_success_manifests(monkeypatch, tmp_path):
    import run_robustness as runner

    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    data = tmp_path/'data/processed'
    data.mkdir(parents=True)
    pd.DataFrame(dict(date=['2020-01-01'])).to_csv(data/'market_features.csv', index=False)
    monkeypatch.setattr(runner, 'load_panel', lambda *a, **k: pd.DataFrame())
    def fail(*args):
        raise RuntimeError('synthetic audit failure')
    monkeypatch.setattr(runner, 'audit_news', fail)
    out = tmp_path/'runs/study'
    out.mkdir(parents=True)
    # A failed initialization establishes a valid protocol before a later continuation.
    with pytest.raises(RuntimeError, match='audit failure'):
        runner.main(['--out-dir', str(out)])
    for name in ['run_manifest.json', 'demo_manifest.json']:
        (out/name).write_text('{}')
    with pytest.raises(RuntimeError, match='audit failure'):
        runner.main(['--out-dir', str(out), '--resume'])
    assert json.loads((out/'study_status.json').read_text()) == dict(status='failed')
    assert not (out/'run_manifest.json').exists()
    assert not (out/'demo_manifest.json').exists()


def test_real_checkpoint_inference_is_bound_to_changed_weights_without_training(tmp_path):
    """Exercise the producer interface using an untrained tiny model and real tensors."""
    import torch
    import inference
    from dataset import build_datasets
    from models import build_model
    from train import parse_args, save_checkpoint

    args = parse_args(['--model', 'mlp', '--use-sentiment', 'false', '--seq-len', '12', '--hidden', '8'])
    data = Path(__file__).resolve().parents[1]/'data/processed'
    bundle = build_datasets(data, seq_len=12, use_sentiment=False)
    model = build_model('mlp', n_market=len(bundle.meta['market_features']), n_sentiment=0,
                        seq_len=12, hidden=8)
    checkpoint = tmp_path/'tiny.pt'
    save_checkpoint(checkpoint, model, args, bundle, {})
    payload = torch.load(checkpoint, weights_only=False)
    folder = tmp_path/'outputs'
    folder.mkdir()
    metadata = dict(model=args.model, config=payload['config'], dataset=bundle.meta, train_args=vars(args))
    (folder/'tiny_metrics.json').write_text(json.dumps(metadata))
    expected = {split: pd.DataFrame([dict(date=s.date, ticker=s.ticker)
                                    for s in getattr(bundle, split).samples]) for split in ['val', 'test']}
    calls = []
    def infer(command):
        calls.append(command[command.index('--split')+1])
        inference.main(command)
    kwargs = dict(folder=folder, checkpoint=checkpoint, tag='tiny', command=[], expected_args=vars(args),
                  expected_keys=expected, context=dict(test='real inference'), resume=True,
                  train_fn=lambda command: pytest.fail('this test must not train'), inference_fn=infer,
                  checkpoint_payload_fn=lambda path: torch.load(path, map_location='cpu', weights_only=False))
    _, original = ensure_neural_run(**kwargs)
    calls.clear()
    ensure_neural_run(**kwargs)
    assert calls == []
    payload['state_dict']['vol_head.bias'] += 1
    torch.save(payload, checkpoint)
    _, changed = ensure_neural_run(**kwargs)
    assert calls == ['val', 'test']
    assert not np.allclose(original['test'].vol_pred, changed['test'].vol_pred)


def test_robustness_entrypoint_resumes_and_retrains_only_the_missing_run(monkeypatch, tmp_path):
    """Run the orchestration with six mocked fits and real forecast keys/metrics."""
    import shutil
    import run_robustness as runner
    import train

    configs = [config for config in runner.CONFIGS if config['name'] in {'mlp', 'full'}]
    monkeypatch.setattr(runner, 'CONFIGS', configs)
    calls = []
    archive = runner.ROOT/'results/member4/review_v2/robustness'

    def fit(command):
        args = train.parse_args(command)
        calls.append(('train', args.tag, args.test_end))
        source = archive/f'test_{args.test_end[:4]}'
        metadata = json.loads((source/f'{args.tag}_metrics.json').read_text())
        metadata['train_args'] = vars(args)
        out, checkpoints = Path(args.out_dir), Path(args.ckpt_dir)
        checkpoints.mkdir(parents=True)
        payload = dict(model_name=metadata['model'], config=metadata['config'],
                       meta=metadata['dataset'], train_args=metadata['train_args'], test_end=args.test_end)
        (checkpoints/f'{args.tag}.pt').write_text(json.dumps(payload))
        (out/f'{args.tag}_metrics.json').write_text(json.dumps(metadata))

    def infer(command):
        args = runner.inference.parse_args(command)
        checkpoint = Path(args.ckpt)
        tag = checkpoint.stem
        source = archive/f"test_{json.loads(checkpoint.read_text())['test_end'][:4]}"
        calls.append(('infer', tag, args.split))
        destination = Path(args.out)
        shutil.copyfile(source/destination.name, destination)
        arrays = sidecar_path(source/destination.name)
        if arrays.exists():
            shutil.copyfile(arrays, sidecar_path(destination))

    monkeypatch.setattr(runner.train, 'main', fit)
    monkeypatch.setattr(runner.inference, 'main', infer)
    monkeypatch.setattr(runner.torch, 'load', lambda path, **kw: json.loads(Path(path).read_text()))
    monkeypatch.setattr(runner, 'paired_block_ci', lambda *a, **k: dict(delta_rmse=0.,
                        ci_low=0., ci_high=0., excludes_zero=False))
    def prepare(frame, market):
        returns = pd.DataFrame(0.01, index=pd.date_range('2021-01-01', periods=3), columns=['A', 'B'])
        return returns, dict(fixed_exposure_50=returns*0+0.25)
    monkeypatch.setattr(runner, 'prepare_panel', prepare)
    monkeypatch.setattr(runner, 'publish_outputs', runner.write_run_manifest)
    out = tmp_path/'study'
    command = ['--out-dir', str(out), '--seeds', '42']
    runner.main(command)
    assert sum(call[0] == 'train' for call in calls) == 6
    assert sum(call[0] == 'infer' for call in calls) == 12
    calls.clear()
    runner.main([*command, '--resume'])
    assert calls == []
    (out/'checkpoints/test_2021/full_seed42.pt').unlink()
    runner.main([*command, '--resume'])
    assert calls == [('train', 'full_seed42', '2021-12-31'),
                     ('infer', 'full_seed42', 'val'), ('infer', 'full_seed42', 'test')]
    assert json.loads((out/'study_status.json').read_text())['status'] == 'complete'


@pytest.mark.parametrize('field', ['model', 'config', 'dataset'])
def test_checkpoint_and_training_summary_must_describe_the_same_run(run, field):
    run.execute()
    path = run.folder/(run.tag+'_metrics.json')
    metadata = json.loads(path.read_text())
    metadata[field] = dict(model='mlp', config=dict(seq_len=3),
                           dataset=dict(feature_policy='eligible_news_v2', maturity_policy='raw_calendar_v2'))[field]
    path.write_text(json.dumps(metadata))
    run.calls.clear()
    with pytest.raises(ValueError, match='Checkpoint and training metadata disagree'):
        run.execute()
    assert run.calls == []
    assert run.state()['status'] == 'failed'
