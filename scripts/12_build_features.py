"""
Phase I - Build model features

One row = one product in one store on one day (day t). The models predict
day t standing at the end of day t-1, so:
  - sales, stockout, weather and news features come from day t-1 or earlier
  - calendar, holiday and promotion features use day t, because a store
    plans them in advance (tested again without promotions in script 13)

Demand features are built twice: "rec_" from recorded sales and "cor_" from
corrected demand, so H3 can compare the two versions fairly.

Outputs:
  data/processed/model_features.parquet
  results/validation/features_report.json

Run:
  python scripts/12_build_features.py
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from config.paths import PROCESSED_DIR, VALIDATION_DIR, ensure_dirs

IN_PATH = PROCESSED_DIR / "model_corrected.parquet"
OUT_PATH = PROCESSED_DIR / "model_features.parquet"
REPORT_PATH = VALIDATION_DIR / "features_report.json"

SERIES = ["store_id", "product_id"]
WEATHER = ["precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]
WARM_UP = 14      # first days have no full two-week history


def demand_features(df, col, prefix):
    """Lags and rolling statistics that stop at day t-1."""
    past = df.groupby(SERIES)[col].shift(1)
    by = [df[k] for k in SERIES]
    out = pd.DataFrame(index=df.index)
    for lag in (1, 2, 7, 14):
        out[f"{prefix}lag{lag}"] = df.groupby(SERIES)[col].shift(lag)
    roll = past.groupby(by)
    for w in (7, 14, 28):
        out[f"{prefix}mean{w}"] = roll.rolling(w, min_periods=min(w, 14)).mean().reset_index(level=[0, 1], drop=True)
    out[f"{prefix}std7"] = roll.rolling(7).std().reset_index(level=[0, 1], drop=True)
    out[f"{prefix}same_weekday_mean"] = (out[f"{prefix}lag7"] + out[f"{prefix}lag14"]) / 2
    # how the product sold yesterday in all sampled stores
    daily = df.groupby(["product_id", "dt"])[col].mean().groupby("product_id").shift(1).rename("x").reset_index()
    out[f"{prefix}product_lag1"] = df[["product_id", "dt"]].merge(daily, how="left")["x"].to_numpy()
    return out


def main():
    ensure_dirs()
    if not IN_PATH.exists():
        print("[STOP] Run scripts/11_correct_censored_demand.py first.")
        sys.exit(1)
    df = pd.read_parquet(IN_PATH).sort_values(SERIES + ["dt"]).reset_index(drop=True)
    df["day"] = (df["dt"] - df["dt"].min()).dt.days + 1          # 1 to 97

    # stockout history, up to yesterday
    g = df.groupby(SERIES)
    by = [df[k] for k in SERIES]
    feat = pd.DataFrame(index=df.index)
    feat["oos_hours_lag1"] = g["stock_hour6_22_cnt"].shift(1)
    feat["oos_hours_lag7"] = g["stock_hour6_22_cnt"].shift(7)
    past_oos = g["stockout_day"].shift(1)
    for w in (7, 14):
        feat[f"oos_days{w}"] = past_oos.groupby(by).rolling(w).mean().reset_index(level=[0, 1], drop=True)
    store_rate = df.groupby(["store_id", "dt"])["stockout_day"].mean().groupby("store_id").shift(1).rename("x")
    feat["store_oos_lag1"] = df[["store_id", "dt"]].merge(store_rate.reset_index(), how="left")["x"].to_numpy()

    # calendar and planned promotions, day t
    feat["weekday"] = df["dt"].dt.dayofweek
    feat["weekend"] = (feat["weekday"] >= 5).astype(int)
    feat["discount_change"] = df["discount"] - g["discount"].shift(1)
    for c in WEATHER:
        feat[f"{c}_lag1"] = g[c].shift(1)

    news_cols = [c for c in df.columns if c.startswith("news_") and c != "news_date"]   # lagged in script 10
    rec = demand_features(df, "sale_amount", "rec_")
    cor = demand_features(df, "demand_corrected", "cor_")
    keep = ["dt", "day", "split", "city_id", "store_id", "product_id", "management_group_id", "first_category_id",
            "second_category_id", "third_category_id", "sale_amount", "demand_corrected", "stockout_day",
            "discount", "holiday_flag", "activity_flag"] + news_cols
    full = pd.concat([df[keep], feat, rec, cor], axis=1)

    # --- leakage test: rebuild features after changing the future -------
    cut = 60
    fake = df.copy()
    late = fake["day"] >= cut
    fake.loc[late, "sale_amount"] = 999.0
    changed = demand_features(fake, "sale_amount", "rec_")
    safe = df["day"] <= cut                    # day 60 itself may only use days 1-59
    unaffected = changed[safe].equals(rec[safe])

    out = full[full["day"] > WARM_UP].reset_index(drop=True)
    x = df.set_index(SERIES + ["dt"])["sale_amount"]
    probe = out.sample(2000, random_state=42)
    yesterday = pd.MultiIndex.from_arrays([probe.store_id, probe.product_id, probe.dt - pd.Timedelta(days=1)])
    features = [c for c in out.columns if c.startswith(("rec_", "cor_"))] + list(feat.columns) + news_cols
    checks = {
        "future_does_not_change_features": bool(unaffected),
        "lag1_equals_yesterday": bool(np.allclose(probe["rec_lag1"], x.reindex(yesterday).to_numpy())),
        "no_missing_values": int(out[features].isna().sum().sum()) == 0,
        "eval_rows_kept": int((out.split == "eval").sum()) == int((df.split == "eval").sum()),
    }
    ok = all(checks.values())
    report = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "overall_status": "PASS" if ok else "FAIL", "warm_up_days_removed": WARM_UP,
              "rows": {"train": int((out.split == "train").sum()), "eval": int((out.split == "eval").sum())},
              "columns": list(out.columns), "missing": {k: int(v) for k, v in out[features].isna().sum().items() if v},
              "checks": checks}
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== FEATURES ===")
    print(f"Rows: train {report['rows']['train']:,} | eval {report['rows']['eval']:,} (first {WARM_UP} days used as history)")
    print(f"History features: {len(features)} | news features: {len(news_cols)}")
    for name, passed in checks.items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    if not ok:
        print("\n[VALIDATION FAILED] Nothing saved.", report["missing"])
        sys.exit(1)
    out.to_parquet(OUT_PATH, index=False)
    print(f"\nSaved:\n  {OUT_PATH}\n  {REPORT_PATH}\n\nOverall status: PASS")


if __name__ == "__main__":
    main()