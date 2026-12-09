import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dataset import build_sample_index, load_panel  # noqa: E402

root = pathlib.Path(__file__).resolve().parents[1]
df = load_panel(root / "data" / "processed")
samples = build_sample_index(df, seq_len=20)

ref = pd.DataFrame(
    [
        {
            "split": s.split,
            "ticker": s.ticker,
            "date": s.date,
            "realised": s.realised,
            "end": s.end,
        }
        for s in samples
    ]
)
labels = df.loc[ref["end"], ["target_trend_1d", "target_vol_5d", "target_return_1d"]].reset_index(drop=True)
ref = ref.join(labels)

print("samples per split:", ref["split"].value_counts().to_dict())
print()
summary = ref.groupby("split").agg(
    n=("target_trend_1d", "size"),
    up_rate=("target_trend_1d", "mean"),
    vol_mean=("target_vol_5d", "mean"),
    ret_mean=("target_return_1d", "mean"),
    date_min=("date", "min"),
    date_max=("date", "max"),
)
print(summary.to_string())
print()
print("per-ticker up-rate by split:")
print(ref.pivot_table(index="ticker", columns="split", values="target_trend_1d", aggfunc="mean").round(4).to_string())
