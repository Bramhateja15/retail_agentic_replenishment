"""
Phase G - Sample 50 stores and join yesterday's news

Steps:
  1. Pick 50 stores from the training data. Every city gets at least one
     store and the rest are shared in proportion to city size.
  2. Keep all products of those stores, for train and eval.
  3. Remove giveaway products (price is zero on at least 90% of training
     days). Their sales do not reflect normal customer demand.
  4. Join the GDELT news features with a ONE-DAY LAG: sales on day t get
     the news of day t-1, so no same-day information is used.

Leakage note: the store sample and the giveaway rule use training data only.

Outputs:
  data/processed/model_base.parquet
  results/validation/sample_and_join_report.json

Run:
  python scripts/10_sample_and_join.py
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from config.paths import CLEANED_DIR, PROCESSED_DIR, VALIDATION_DIR, ensure_dirs

N_STORES = 50
SEED = 42
GIVEAWAY_SHARE = 0.90
KEYS = ["store_id", "product_id"]
TRAIN_DAYS, EVAL_DAYS = 90, 7

TRAIN_PATH = CLEANED_DIR / "freshretailnet_train.parquet"
EVAL_PATH = CLEANED_DIR / "freshretailnet_eval.parquet"
NEWS_PATH = PROCESSED_DIR / "gdelt_daily_china_features.parquet"
OUT_PATH = PROCESSED_DIR / "model_base.parquet"
REPORT_PATH = VALIDATION_DIR / "sample_and_join_report.json"


def allocate(stores_per_city, n):
    """Stores per city: one each, the rest by largest remainder."""
    extra = (n - len(stores_per_city)) * stores_per_city / stores_per_city.sum()
    quota = 1 + np.floor(extra).astype(int)
    order = (extra - np.floor(extra)).sort_values(ascending=False, kind="stable").index
    for city in order[: n - quota.sum()]:
        quota[city] += 1
    return quota.clip(upper=stores_per_city)


def sample_stores(stores, n, seed):
    """Return the sorted ids of the sampled stores."""
    rng = np.random.default_rng(seed)
    quota = allocate(stores.groupby("city_id").size(), n)
    chosen = []
    for city, k in quota.items():
        ids = np.sort(stores.loc[stores.city_id == city, "store_id"].to_numpy())
        chosen += rng.choice(ids, size=k, replace=False).tolist()
    return sorted(int(s) for s in chosen), quota


def giveaway_products(train_all):
    """Products with a zero price on at least 90% of training rows."""
    share = (train_all["discount"] == 0).groupby(train_all["product_id"]).mean()
    return sorted(int(p) for p in share[share >= GIVEAWAY_SHARE].index)


def main():
    ensure_dirs()
    for p in (TRAIN_PATH, EVAL_PATH, NEWS_PATH):
        if not p.exists():
            print(f"[STOP] Missing file: {p}")
            sys.exit(1)

    light = pd.read_parquet(TRAIN_PATH, columns=["city_id", "store_id", "product_id", "discount", "sale_amount"])
    stores = light[["city_id", "store_id"]].drop_duplicates()
    chosen, quota = sample_stores(stores, N_STORES, SEED)
    giveaways = giveaway_products(light)
    give_volume = light.loc[light.product_id.isin(giveaways), "sale_amount"].sum() / light["sale_amount"].sum()
    del light

    parts = []
    for split, path in (("train", TRAIN_PATH), ("eval", EVAL_PATH)):
        part = pd.read_parquet(path, filters=[("store_id", "in", chosen)])
        part["split"] = split
        parts.append(part)
    df = pd.concat(parts, ignore_index=True)
    rows_sampled = len(df)
    df = df[~df["product_id"].isin(giveaways)]
    rows_removed = rows_sampled - len(df)
    df = df.sort_values(KEYS + ["dt"]).reset_index(drop=True)

    news = pd.read_parquet(NEWS_PATH)
    news_cols = [c for c in news.columns if c.endswith(("_share", "_mean"))]
    news = news[["dt"] + news_cols].copy()
    news["news_date"] = news["dt"]
    news["dt"] = (news["dt"] + pd.Timedelta(days=1)).astype(df["dt"].dtype)
    rows_before = len(df)
    df = df.merge(news, on="dt", how="left", validate="many_to_one")

    days = df.groupby(KEYS + ["split"]).size().unstack()
    checks = {
        "stores": int(df.store_id.nunique()) == N_STORES,
        "all_18_cities": int(df.city_id.nunique()) == 18,
        "every_series_complete": bool((days["train"] == TRAIN_DAYS).all() and (days["eval"] == EVAL_DAYS).all()),
        "no_duplicate_keys": not df.duplicated(KEYS + ["dt"]).any(),
        "rows_unchanged_by_join": len(df) == rows_before,
        "no_missing_news": int(df[news_cols].isna().sum().sum()) == 0,
        "news_is_exactly_one_day_old": bool(((df.dt - df.news_date) == pd.Timedelta(days=1)).all()),
        "eval_after_train": bool(df.loc[df.split == "eval", "dt"].min() > df.loc[df.split == "train", "dt"].max()),
    }
    ok = all(checks.values())
    tr = df[df.split == "train"]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "overall_status": "PASS" if ok else "FAIL",
        "seed": SEED,
        "stores_per_city": {int(k): int(v) for k, v in quota.items()},
        "sampled_store_ids": chosen,
        "giveaway_products_removed": giveaways,
        "giveaway_share_of_full_train_volume": round(float(give_volume), 4),
        "giveaway_rows_removed_from_sample": int(rows_removed),
        "rows": {"train": int(len(tr)), "eval": int((df.split == "eval").sum())},
        "series": int(len(days)), "products": int(df.product_id.nunique()),
        "train_stockout_day_share": round(float((tr.stock_hour6_22_cnt > 0).mean()), 4),
        "train_mean_daily_sales": round(float(tr.sale_amount.mean()), 4),
        "remaining_zero_discount_rows": int((df.discount == 0).sum()),
        "news_columns": news_cols,
        "checks": checks,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not ok:
        print("[VALIDATION FAILED] Nothing saved.", json.dumps(checks, indent=2))
        sys.exit(1)
    df.to_parquet(OUT_PATH, index=False)

    print("=== SAMPLE AND JOIN ===")
    print(f"Stores: {N_STORES} from {len(quota)} cities | series: {len(days):,} | products: {report['products']}")
    print(f"Rows: train {report['rows']['train']:,} | eval {report['rows']['eval']:,}")
    print(f"Giveaway products removed: {giveaways} ({rows_removed:,} sampled rows, "
          f"{give_volume:.1%} of full training volume)")
    print(f"Stockout days in sample: {report['train_stockout_day_share']:.1%} (full training data: 44.3%)")
    print(f"Mean daily sales in sample: {report['train_mean_daily_sales']}")
    print(f"News columns joined with a 1-day lag: {len(news_cols)}")
    for name, passed in checks.items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    print(f"\nSaved:\n  {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.1f} MB)\n  {REPORT_PATH}")
    print("\nOverall status: PASS")


if __name__ == "__main__":
    main()