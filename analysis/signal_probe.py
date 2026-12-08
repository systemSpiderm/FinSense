"""Diagnostic: how much signal is actually in these features?

Fits simple models (no sequence modelling) on the *last day* of each window and
reports validation/test AUC + volatility R2.  This is the ceiling any deep model
can realistically approach; if a logistic regression also sits at 0.50 there is
no linear signal to find and the neural results are not a training bug.
"""

import pathlib
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, r2_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dataset import MARKET_FEATURES, SENTIMENT_FEATURES, build_datasets  # noqa: E402

root = pathlib.Path(__file__).resolve().parents[1]
bundle = build_datasets(root / "data" / "processed", seq_len=20)

cols = MARKET_FEATURES + SENTIMENT_FEATURES
n_market = len(MARKET_FEATURES)


def matrix(dataset):
    ends = np.array([s.end for s in dataset.samples])
    market = dataset._market.numpy()[ends]
    sent = dataset._sentiment.numpy()[ends]
    X = np.concatenate([market, sent], axis=1)
    y_trend = np.array([dataset.raw_trend[e] for e in ends])
    y_vol = np.array([dataset.raw_vol[e] for e in ends])
    return X, y_trend, y_vol


Xtr, ytr, vtr = matrix(bundle.train)
Xva, yva, vva = matrix(bundle.val)
Xte, yte, vte = matrix(bundle.test)
print(f"train {Xtr.shape} val {Xva.shape} test {Xte.shape}  n_features={len(cols)}")

scaler = StandardScaler().fit(Xtr)
Xtr_s, Xva_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xva), scaler.transform(Xte)


def auc_report(name, model, cols_idx=None):
    if cols_idx is None:
        a, b = Xtr_s, Xva_s
        c = Xte_s
    else:
        a, b, c = Xtr_s[:, cols_idx], Xva_s[:, cols_idx], Xte_s[:, cols_idx]
    fitted = model.fit(a, ytr)
    val_auc = roc_auc_score(yva, fitted.predict_proba(b)[:, 1])
    test_auc = roc_auc_score(yte, fitted.predict_proba(c)[:, 1])
    print(f"{name:38s} val={val_auc:.4f}  test={test_auc:.4f}")
    return fitted


print("\nLogisticRegression (direction AUC)")
lr = auc_report("  all 30 features", LogisticRegression(max_iter=2000, C=1.0))
auc_report("  market features only",
           LogisticRegression(max_iter=2000, C=1.0), list(range(n_market)))
auc_report("  sentiment features only",
           LogisticRegression(max_iter=2000, C=1.0), list(range(n_market, len(cols))))

print("\nHistGradientBoosting (direction AUC, nonlinear)")
hgb = HistGradientBoostingClassifier(
    max_iter=300, learning_rate=0.05, max_depth=3, l2_regularization=1.0,
    min_samples_leaf=40, random_state=42,
).fit(Xtr, ytr)
print(f"  all features                     val={roc_auc_score(yva, hgb.predict_proba(Xva)[:, 1]):.4f}"
      f"  test={roc_auc_score(yte, hgb.predict_proba(Xte)[:, 1]):.4f}")

print("\nBaselines (no model)")
print(f"  always-up accuracy: val={yva.mean():.4f} test={yte.mean():.4f}")

ridge = Ridge(alpha=10.0).fit(Xtr_s, vtr)
print("\nRidge (volatility R2)")
print(f"  val  {r2_score(vva, ridge.predict(Xva_s)):.4f}")
print(f"  test {r2_score(vte, ridge.predict(Xte_s)):.4f}")

hgb_r = HistGradientBoostingRegressor(
    max_iter=300, learning_rate=0.05, max_depth=3, l2_regularization=1.0,
    min_samples_leaf=40, random_state=42,
).fit(Xtr, vtr)
print("HistGradientBoosting (volatility R2)")
print(f"  val  {r2_score(vva, hgb_r.predict(Xva)):.4f}")
print(f"  test {r2_score(vte, hgb_r.predict(Xte)):.4f}")

print("\nTop |coef| for direction (logistic):")
order = np.argsort(-np.abs(lr.coef_[0]))
for i in order[:8]:
    print(f"  {cols[i]:26s} {lr.coef_[0][i]:+.4f}")

print("\nTrain correlation with next-day direction (top 8):")
corr = [(cols[i], float(np.corrcoef(Xtr[:, i], ytr)[0, 1])) for i in range(len(cols))]
for name, c in sorted(corr, key=lambda kv: -abs(kv[1]))[:8]:
    print(f"  {name:26s} {c:+.4f}")

