"""Recompute the error figures quoted in the README and report from the committed final LightGBM models.

No training happens here. It reads data/features_h{15,60}.parquet (build them with `python -m src.features` if they
are missing), predicts the 2019 test rows with models/lgbm_h{15,60}_final.joblib and prints:
  * the headline MAE, RMSE and WAPE
  * the share of the total absolute error carried by the worst 1% of rows, and how those rows split by
    "sudden change" quartile, by actual flow below 20% of the sensor's usual level, and by an exact-zero reading
  * the coverage of the app's 80% interval (results/app/error_quantiles.json), overall and for warm and cold sensors
  * the dropout example of 2019-09-20 12:00
Run from the repository root:   python scripts/check_error_claims.py"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import ALL_FEATURES, build_features      # noqa: E402

Q = json.loads((ROOT / "results" / "app" / "error_quantiles.json").read_text())
F = pd.read_parquet(ROOT / "data" / "flow_15min_100.parquet")

for h in (15, 60):
    path = ROOT / "data" / f"features_h{h}.parquet"
    d = pd.read_parquet(path) if path.exists() else build_features(h)
    te = d[d["split"] == "test"].copy()
    m = joblib.load(ROOT / "models" / f"lgbm_h{h}_final.joblib")
    te["pred"] = m.predict(te[ALL_FEATURES].to_numpy("float32")) * te["sc"].to_numpy("float64")
    err = te["pred"] - te["y_raw"]
    ae = err.abs()
    print(f"\n=== {h}-minute horizon, {len(te):,} test rows (LightGBM, final model) ===")
    print(f"MAE {ae.mean():.2f}   RMSE {np.sqrt((err ** 2).mean()):.2f}   WAPE {ae.sum() / te['y_raw'].sum() * 100:.2f}%")

    change = (te["y"] - te["flow_t"]).abs().rank(method="first")
    quartile = pd.qcut(change, 4, labels=["Q1", "Q2", "Q3", "Q4"])
    worst = ae.nlargest(int(len(te) * 0.01)).index
    low = te["y_raw"] < 0.2 * te["sc"]
    print(f"worst 1% ({len(worst):,} rows) carry {ae[worst].sum() / ae.sum() * 100:.1f}% of the total absolute error")
    print(f"  in the most sudden quartile: {(quartile[worst] == 'Q4').mean() * 100:.1f}%  (all rows: 25.0%)")
    print(f"  actual flow below 20% of usual: {low[worst].mean() * 100:.1f}%  (all rows: {low.mean() * 100:.1f}%, "
          f"{te.loc[low, 'target_time'].dt.hour.isin([22, 23, 0, 1, 2, 3, 4, 5]).mean() * 100:.0f}% of them between 22:00 and 05:59)")
    print(f"  actual flow exactly 0: {(te.loc[worst, 'y_raw'] == 0).mean() * 100:.1f}%")

    q = Q[str(h)]
    inside = (te["y_raw"] >= te["pred"] + te["sc"] * q["q10"]) & (te["y_raw"] <= te["pred"] + te["sc"] * q["q90"])
    print(f"80% interval coverage: {inside.mean() * 100:.1f}%  (warm {inside[te['role'] == 'warm'].mean() * 100:.1f}%, "
          f"cold {inside[te['role'] == 'cold'].mean() * 100:.1f}%)")

from src.imputation import causal_fill, scale_factors      # noqa: E402

t = pd.Timestamp("2019-09-20 12:00")
usual = scale_factors(causal_fill(F)[0]).loc[t - pd.Timedelta(minutes=15)]     # the sensor's usual flow, known before t
print(f"\n{t}: {int((F.loc[t] == 0).sum())} of {F.shape[1]} sensors read exactly 0 and "
      f"{int((F.loc[t] < 0.2 * usual).sum())} were below 20% of their usual level "
      f"(the neighbouring bins have {int((F.loc[t - pd.Timedelta(minutes=15)] == 0).sum())} and "
      f"{int((F.loc[t + pd.Timedelta(minutes=15)] == 0).sum())} zeros)")
