"""
Phase K - Why did H3 fail? A controlled experiment (supplementary)

This test was ADDED AFTER H3 was rejected and must be reported that way.

Problem: real demand on stockout days is unknown, so script 13 can only
score days without a stockout. If those days have lower demand, scoring is
unfair to a model trained on corrected demand.

Experiment with a known truth:
  1. Search the full training data for store-products that were in stock on
     at least 80% of days, so their recorded sales are close to real demand.
     (The 50-store sample has too few of them.)
  2. Create artificial stockouts: give each day a limited stock and let the
     real hourly sales use it up. Busy days sell out more often, as in real
     life. The stock level is set so about 45% of days have a stockout.
  3. Correct the artificial stockouts with the method of script 11.
  4. Train the same LightGBM on recorded and on corrected demand.
  5. Score both against the TRUE demand in two ways:
       normal days only = the only test possible with real data
       all days         = the test we really want
  Repeated for 3 stock settings and 3 random seeds over the 4 CV windows.

Output: results/models/h3_explanation.json
Run:    python scripts/14_test_h3_explanation.py
"""

import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from config.paths import CLEANED_DIR, RESULTS_DIR


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s10 = load_script("10_sample_and_join")
s11 = load_script("11_correct_censored_demand")
s12 = load_script("12_build_features")

RESULTS = RESULTS_DIR / "models" / "model_results.json"
OUT = RESULTS_DIR / "models" / "h3_explanation.json"
SEEDS = [1, 2, 3]
MIN_IN_STOCK, TARGET_RATE = 0.80, 0.45
# How random the stock level is. Low noise: stockouts happen almost only on busy
# days. High noise: stockouts are closer to random. The truth is unknown, so we try three.
NOISE_LEVELS = {"strong link to demand": 0.25, "medium link": 0.5, "weak link": 1.0}
CV_WINDOWS = [(63, 69), (70, 76), (77, 83), (84, 90)]
EXTRA = ["city_id", "management_group_id", "first_category_id", "second_category_id", "third_category_id",
         "discount", "activity_flag", "holiday_flag", "weekday", "weekend"]


def sell_with_limited_stock(sales, stock):
    """Real hourly sales until the stock is gone. Returns (sales, out-of-stock flags)."""
    before = np.cumsum(sales, axis=1) - sales
    sold = np.clip(stock[:, None] - before, 0, sales)
    sold_out = sales.sum(axis=1) > stock
    flags = (before >= stock[:, None]) & sold_out[:, None]
    flags[sold_out & ~flags.any(axis=1), -1] = True
    return sold, flags.astype(int)


def main():
    path = CLEANED_DIR / "freshretailnet_train.parquet"
    light = pd.read_parquet(path, columns=["store_id", "product_id", "stock_hour6_22_cnt", "discount"])
    light["ok"] = light.stock_hour6_22_cnt == 0
    light = light[~light.product_id.isin(s10.giveaway_products(light))]
    good = light.groupby(["store_id", "product_id"])["ok"].mean()
    good = good[good >= MIN_IN_STOCK].index
    del light
    settings = json.loads(RESULTS.read_text(encoding="utf-8"))["chosen_settings"]["reg"]["LightGBM"]
    df = pd.read_parquet(path, filters=[("store_id", "in", sorted({int(i[0]) for i in good}))])
    df = df[pd.MultiIndex.from_frame(df[["store_id", "product_id"]]).isin(good)]
    df = df.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)
    n_series = df.groupby(["store_id", "product_id"]).ngroups
    df["day"] = (df.dt - df.dt.min()).dt.days + 1
    df["weekday"] = df.dt.dt.dayofweek
    df["weekend"] = (df.weekday >= 5).astype(int)
    truth_known = (df.stock_hour6_22_cnt == 0).to_numpy()

    hourly = np.stack(df.hours_sale.to_numpy())[:, 6:22].astype(float)
    night = df.sale_amount.to_numpy() - hourly.sum(axis=1)
    true = df.sale_amount.to_numpy()
    series = df.groupby(["store_id", "product_id"]).ngroup().to_numpy()
    cat = df.groupby("third_category_id").ngroup().to_numpy()
    cat_of_series = pd.Series(cat).groupby(series).first().to_numpy()
    day = df.day.to_numpy()
    usual = pd.Series(hourly.sum(axis=1)).groupby(series).transform("mean").to_numpy()

    all_runs = {}
    for link, sigma in NOISE_LEVELS.items():
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            noise = np.exp(rng.normal(0, sigma, len(df)))
            # one multiplier for all days, set so that about 45% of days sell out
            level = np.quantile(hourly.sum(axis=1) / np.maximum(usual * noise, 1e-9), 1 - TARGET_RATE)
            sold, flags = sell_with_limited_stock(hourly, level * usual * noise)
            clean = flags.sum(axis=1) == 0

            share, usual_seen = s11.learn(sold, series, cat, cat_of_series, clean & (day <= 62))
            a = (share[series] * (1 - flags)).sum(axis=1)
            fixed = np.where(clean, sold.sum(axis=1), s11.stable(sold.sum(axis=1), a, usual_seen[series], k=1))
            df["recorded"], df["corrected"] = sold.sum(axis=1) + night, fixed + night

            feats = {"recorded": s12.demand_features(df, "recorded", "x_"), "corrected": s12.demand_features(df, "corrected", "x_")}
            test_all = np.zeros(len(df), bool)
            pred = {k: np.zeros(len(df)) for k in feats}
            for kind, f in feats.items():
                X = pd.concat([df[EXTRA], f], axis=1)
                for lo, hi in CV_WINDOWS:
                    tr, te = (day > 14) & (day < lo), (day >= lo) & (day <= hi)
                    m = LGBMRegressor(learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                      min_child_samples=50, random_state=42, verbose=-1, **settings)
                    pred[kind][te] = np.clip(m.fit(X[tr], df[kind][tr]).predict(X[te]), 0, None)
                    test_all |= te
            row = {"seed": seed, "stockout_day_share": round(float((~clean).mean()), 4),
                   "true_demand_normal_days": round(float(true[test_all & truth_known & clean].mean()), 4),
                   "true_demand_stockout_days": round(float(true[test_all & truth_known & ~clean].mean()), 4)}
            for name, mask in (("normal_days_only", test_all & truth_known & clean), ("all_days", test_all & truth_known)):
                row[name] = {k: {"WAPE": round(s11.wape(true[mask], p[mask]), 4), "bias": round(s11.bias(true[mask], p[mask]), 4)}
                             for k, p in pred.items()}
            all_runs.setdefault(link, []).append(row)
            print(f"{link}, seed {seed}: normal days {row['normal_days_only']['recorded']['WAPE']:.2%} vs {row['normal_days_only']['corrected']['WAPE']:.2%}"
                  f" | all days {row['all_days']['recorded']['WAPE']:.2%} vs {row['all_days']['corrected']['WAPE']:.2%}")

    summary = {}
    for link, runs in all_runs.items():
        summary[link] = {"true_demand_normal_days": round(float(np.mean([r["true_demand_normal_days"] for r in runs])), 3),
                         "true_demand_stockout_days": round(float(np.mean([r["true_demand_stockout_days"] for r in runs])), 3)}
        for name in ("normal_days_only", "all_days"):
            gap = np.array([r[name]["recorded"]["WAPE"] - r[name]["corrected"]["WAPE"] for r in runs])
            summary[link][name] = {
                **{f"{k}_{m}": round(float(np.mean([r[name][k][m] for r in runs])), 4)
                   for k in ("recorded", "corrected") for m in ("WAPE", "bias")},
                "gain": round(float(gap.mean()), 4), "gain_range": [round(float(gap.min()), 4), round(float(gap.max()), 4)]}
    report = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "note": "Supplementary experiment added after H3 was rejected.",
              "series_used": int(n_series), "rows_with_known_truth": int(truth_known.sum()),
              "summary": summary, "runs": all_runs}
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== H3 EXPLANATION ({n_series:,} well-stocked series, {len(SEEDS)} seeds each) ===")
    for link, x in summary.items():
        print(f"\n{link}: true demand {x['true_demand_normal_days']} on normal days, {x['true_demand_stockout_days']} on stockout days")
        for name, title in (("normal_days_only", "scored on normal days only"), ("all_days", "scored on ALL days")):
            r = x[name]
            print(f"  {title:27s} recorded {r['recorded_WAPE']:.2%} (bias {r['recorded_bias']:+.1%})   "
                  f"corrected {r['corrected_WAPE']:.2%} (bias {r['corrected_bias']:+.1%})   gain {r['gain']:+.2%}")
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()