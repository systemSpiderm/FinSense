"""Training-only volatility baselines and within-stock diagnostic metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

VOL_FEATURES = ['realized_vol_5d', 'realized_vol_10d', 'realized_vol_20d']
BASELINE_DIRECTION_PROVENANCE = dict(
    always_up_historical_vol='always_up',
    train_prior_mean='pooled_training_prior',
    ridge_vol_history='pooled_training_prior',
    train_ticker_mean='per_ticker_training_prior',
)


def direction_provenance(model_name, training_objective=None):
    """Classify the actual producer without inferring provenance from probability values."""
    if model_name in BASELINE_DIRECTION_PROVENANCE:
        if training_objective is not None:
            raise ValueError('A deterministic baseline cannot have a neural training objective')
        return BASELINE_DIRECTION_PROVENANCE[model_name]
    if model_name not in {'mlp', 'lstm', 'bilstm_concat', 'finsense_vol'}:
        raise ValueError(f'Unknown direction producer: {model_name}')
    if training_objective not in {'joint', 'volatility'}:
        raise ValueError(f'Unknown direction training objective: {training_objective}')
    return 'learned_probability' if training_objective == 'joint' else 'volatility_only_placeholder'


def volatility_diagnostics(frame):
    """Within-stock R² uses realised evaluation-period means as a diagnostic denominator."""
    truth = frame.vol_true.to_numpy(dtype=float)
    prediction = frame.vol_pred.to_numpy(dtype=float)
    centred_truth = truth-frame.groupby('ticker').vol_true.transform('mean').to_numpy()
    centred_pred = prediction-frame.groupby('ticker').vol_pred.transform('mean').to_numpy()
    within = float(np.square(centred_truth).sum())
    total = float(np.square(truth-truth.mean()).sum())
    correlation = float('nan')
    if np.std(centred_truth) > 1e-12 and np.std(centred_pred) > 1e-12:
        correlation = float(np.corrcoef(centred_truth, centred_pred)[0, 1])
    return dict(within_ticker_r2=1-float(np.square(truth-prediction).sum())/within if within else float('nan'),
                within_ticker_corr=correlation,
                between_ticker_variance_share=1-within/total if total else float('nan'))


def fit_baselines(train, validation):
    """All coefficients/scalers use training rows, Ridge penalty uses validation RMSE."""
    candidates = []
    models = []
    for alpha in [0.1, 1.0, 10.0, 100.0]:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(train[VOL_FEATURES], train.target_vol_5d)
        prediction = np.maximum(model.predict(validation[VOL_FEATURES]), 0)
        rmse = float(np.sqrt(np.mean((prediction-validation.target_vol_5d)**2)))
        candidates.append(dict(alpha=alpha, val_rmse=rmse))
        models.append(model)
    selected = int(np.argmin([row['val_rmse'] for row in candidates]))
    return dict(prior=float(train.target_trend_1d.mean()), mean=float(train.target_vol_5d.mean()),
                ticker_mean=train.groupby('ticker').target_vol_5d.mean(),
                ticker_prior=train.groupby('ticker').target_trend_1d.mean(),
                ridge=models[selected], ridge_alpha=candidates[selected]['alpha'], candidates=candidates)


def baseline_predictions(frame, panel, fitted):
    """Return inference-compatible frames aligned to the supplied keys and truth."""
    features = frame[['date', 'ticker']].merge(panel[['date', 'ticker', *VOL_FEATURES]],
                                              on=['date', 'ticker'], validate='1:1')
    predictions = dict(
        train_prior_mean=np.full(len(frame), fitted['mean']),
        train_ticker_mean=frame.ticker.map(fitted['ticker_mean']).to_numpy(),
        always_up_historical_vol=features.realized_vol_20d.to_numpy(),
        ridge_vol_history=np.maximum(fitted['ridge'].predict(features[VOL_FEATURES]), 0),
    )
    output = {}
    for name, values in predictions.items():
        result = frame.copy()
        result['vol_pred'] = values
        result['trend_prob'] = fitted['prior']
        if name == 'always_up_historical_vol':
            result['trend_prob'] = 1.0
        elif name == 'train_ticker_mean':
            result['trend_prob'] = result.ticker.map(fitted['ticker_prior'])
        result['trend_pred'] = (result.trend_prob >= 0.5).astype(int)
        # DataFrame attrs carry descriptive metadata without changing forecast columns.
        result.attrs['direction_provenance'] = direction_provenance(name)
        output[name] = result
    return output
