"""Reproduce purged ablations, validation-only LR selection, evaluation and backtests."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys

from run_experiments import CONFIGS, COMMON
from dataset import FEATURE_POLICIES

ROOT = Path(__file__).resolve().parents[1]


def run(script, args, log):
    command = [sys.executable, str(ROOT / 'src' / script), *map(str, args)]
    print(' '.join(command), flush=True)
    with log.open('w') as handle:
        subprocess.run(command, cwd=ROOT, env={**os.environ, 'OMP_NUM_THREADS': '1',
                       'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'},
                       stdout=handle, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--feature-policy', choices=FEATURE_POLICIES, default='eligible_news_v2')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'results' / 'member4' / 'review_v2')
    parser.add_argument('--skip-training', action='store_true', help='Reuse this run directory checkpoints')
    args = parser.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    archived = (ROOT/'results'/'member4').resolve()
    if out == archived and args.feature_policy != 'legacy_v1':
        raise ValueError('Use a new output directory for the corrected feature policy')
    ckpts = ROOT/'checkpoints'/'member4'/'review_v2'
    if out == archived:
        ckpts = ROOT/'checkpoints'/'member4'
    elif out != (ROOT/'results'/'member4'/'review_v2').resolve():
        ckpts = out/'checkpoints'
    configs = [*CONFIGS, dict(tag='ablation_no_decay', model='finsense_vol',
               extra=['--use-decay', 'false'], note='Zero all three historical sentiment decay channels')]
    protocol = dict(train_end='2021-12-31', val_end='2022-12-31', epochs=args.epochs,
                    seed=42, purge_boundaries=True, configs=configs,
                    lr_candidates=[0.0005, 0.001], selection='minimum validation loss',
                    trading=dict(execution_lag=1, cost_bps=10, annual_vol_target=0.15,
                                 max_gross_exposure=1.0, risk_free_rate=0.0))
    if args.feature_policy != 'legacy_v1':
        protocol['feature_policy'] = args.feature_policy
    if not args.skip_training:
        (out / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    elif not (out / 'protocol.json').exists():
        raise FileNotFoundError('Reusing training requires an existing protocol.json')
    elif json.loads((out/'protocol.json').read_text()).get('feature_policy', 'legacy_v1') != args.feature_policy:
        raise ValueError('Saved run feature policy differs from the requested policy')
    for cfg in configs:
        tag = cfg['tag']
        if not args.skip_training:
            run('train.py', ['--model', cfg['model'], '--tag', tag, '--epochs', args.epochs,
                            '--out-dir', out, '--ckpt-dir', ckpts, '--feature-policy', args.feature_policy, *COMMON, *cfg['extra']],
                out / f'train_{tag}.log')
    # Compare the predeclared full-model learning rates on validation loss only.
    candidate = 'tune_full_lr001'
    if not args.skip_training:
        run('train.py', ['--model', 'finsense_vol', '--tag', candidate, '--epochs', args.epochs,
                        '--out-dir', out, '--ckpt-dir', ckpts, '--feature-policy', args.feature_policy, *COMMON, '--lr', '0.001'],
            out / f'train_{candidate}.log')
    choices = []
    for tag in ['finsense_vol_gated_attn', candidate]:
        payload = json.loads((out / f'{tag}_metrics.json').read_text())
        choices.append(dict(tag=tag, lr=payload['train_args']['lr'],
                            val_loss=payload['val']['loss'], best_epoch=payload['best_epoch']))
    selected = min(choices, key=lambda row: row['val_loss'])['tag']
    (out / 'validation_selection.json').write_text(json.dumps(dict(candidates=choices, selected=selected), indent=2))
    tags = [cfg['tag'] for cfg in configs] + [candidate]
    for tag in tags:
        metadata = json.loads((out/f'{tag}_metrics.json').read_text())
        if metadata['dataset'].get('feature_policy', 'legacy_v1') != args.feature_policy:
            raise ValueError(f'{tag}: saved checkpoint metadata uses a different feature policy')
        for split in ['val', 'test']:
            run('inference.py', ['--ckpt', ckpts / f'{tag}.pt', '--split', split,
                                '--out', out / f'pred_{tag}_{split}.csv'], out / f'inference_{tag}_{split}.log')
    run('evaluate.py', ['--results-dir', out], out / 'evaluate.log')
    run('backtest.py', ['--results-dir', out], out / 'backtest.log')
    for name in ['ablation_table.csv', 'equity_curve.png', 'backtest_summary.csv']:
        shutil.copyfile(out / name, ROOT / 'results' / name)
    print(f'Completed Member 4 outputs in {out}', flush=True)


if __name__ == '__main__':
    main()
