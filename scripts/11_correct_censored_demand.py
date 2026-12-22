"""
Phase H - Correct demand that was hidden by stockouts

Idea:
  On a stockout day, recorded sales only cover the hours in stock. We learn
  what share of a product's daily sales normally falls in each opening hour
  (6am to 10pm) and use it to estimate the sales that were lost.

    a      = share of normal sales in the hours that were in stock
    simple = recorded sales / a                       (method in the proposal)
    stable = recorded + (1 - a) * rate                (method used here)
    rate   = (recorded + k * usual) / (a + k)

  "usual" is the product's normal demand on days without a stockout. The
  simple method explodes when a is small, for example when a product sells
  out at 8am. The stable method then leans on usual demand instead.
  k = 0 gives the simple method, a very large k uses usual demand only.

Validation (training days only, in time order):
  days 1-42 learn the patterns, days 43-52 choose k, days 53-62 are the test.
  Real sales are hidden on days WITHOUT a stockout, so the truth is known:
    random  = a random 10% of opening hours (test promised in the proposal)
    evening = all hours after a sell-out time drawn from real stockouts

Leakage note: days 63-90 are the cross-validation test windows in script 13
and eval is the final test. Neither is used to learn the correction.

Outputs:
  data/processed/model_corrected.parquet
  results/validation/demand_correction_report.json

Run:
  python scripts/11_correct_censored_demand.py
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from config.paths import PROCESSED_DIR, VALIDATION_DIR, ensure_dirs

IN_PATH = PROCESSED_DIR / "model_base.parquet"
OUT_PATH = PROCESSED_DIR / "model_corrected.parquet"
REPORT_PATH = VALIDATION_DIR / "demand_correction_report.json"

SEED = 42
OPEN = slice(6, 22)                      # opening hours 6am to 10pm
N_HOURS = 16
LEARN_END, TUNE_END, FIT_END = 42, 52, 62  # day numbers inside training
K_GRID = [0.25, 0.5, 1, 2, 5, 10]
SHARE_PRIOR = 10                         # pulls thin series towards their category
USUAL_PRIOR = 3
MIN_SHARE = 0.25                         # floor for the simple method
HIDE_SHARE = 0.10
N_BOOT = 1000


def wape(true, pred):
    return float(np.abs(true - pred).sum() / true.sum())


def bias(true, pred):
    return float((pred.sum() - true.sum()) / true.sum())


def sums_by_group(values, group, n):
    out = np.zeros((n, values.shape[1]))
    np.add.at(out, group, values)
    return out


def learn(sales, series, cat, cat_of_series, mask):
    """Hourly shares and usual demand per series, from stockout-free days."""
    s, sid, cid = sales[mask], series[mask], cat[mask]
    overall = s.sum(axis=0) / s.sum()
    by_cat = sums_by_group(s, cid, cat.max() + 1)
    cat_share = (by_cat + 20 * overall) / (by_cat.sum(axis=1, keepdims=True) + 20)
    by_series = sums_by_group(s, sid, len(cat_of_series))
    total = by_series.sum(axis=1)
    share = (by_series + SHARE_PRIOR * cat_share[cat_of_series]) / (total[:, None] + SHARE_PRIOR)

    n_cat = np.bincount(cid, minlength=cat.max() + 1)
    cat_mean = np.where(n_cat > 0, by_cat.sum(axis=1) / np.maximum(n_cat, 1), s.sum() / len(s))
    n_series = np.bincount(sid, minlength=len(cat_of_series))
    usual = (total + USUAL_PRIOR * cat_mean[cat_of_series]) / (n_series + USUAL_PRIOR)
    return share, usual


def simple(recorded, a, usual):
    return np.where(a >= MIN_SHARE, recorded / np.maximum(a, MIN_SHARE), np.maximum(recorded, usual))


def stable(recorded, a, usual, k):
    rate = (recorded + k * usual) / (a + k)
    return recorded + (1 - a) * rate


def real_stockout_shape(out_of_stock):
    """Describe real stockouts and return the sell-out hours of evening ones."""
    starts = np.diff(np.c_[np.zeros(len(out_of_stock), int), out_of_stock], axis=1) == 1
    one_block = starts.sum(axis=1) == 1
    evening = one_block & (out_of_stock[:, -1] == 1)
    first_hour = N_HOURS - out_of_stock[evening].sum(axis=1)
    return first_hour, float(one_block.mean()), float(evening.mean())


def hide(n, kind, first_hours, rng):
    """1 = hour hidden."""
    if kind == "random":
        return (rng.random((n, N_HOURS)) < HIDE_SHARE).astype(int)
    start = rng.choice(first_hours, n)
    return (np.arange(N_HOURS)[None, :] >= start[:, None]).astype(int)


def make_trial(sales, series, mask, kind, first_hours, share, usual, rng):
    hidden = hide(int(mask.sum()), kind, first_hours, rng)
    keep = hidden.sum(axis=1) > 0
    s, hidden, sid = sales[mask][keep], hidden[keep], series[mask][keep]
    return {"true": s.sum(axis=1), "recorded": (s * (1 - hidden)).sum(axis=1),
            "a": (share[sid] * (1 - hidden)).sum(axis=1), "usual": usual[sid]}, keep


def store_bootstrap(true, p_old, p_new, store, rng):
    """95% CI of the WAPE reduction, resampling whole stores."""
    ids, idx = np.unique(store, return_inverse=True)
    e_old = np.bincount(idx, weights=np.abs(true - p_old))
    e_new = np.bincount(idx, weights=np.abs(true - p_new))
    y = np.bincount(idx, weights=true)
    pick = rng.integers(0, len(ids), (N_BOOT, len(ids)))
    diff = (e_old[pick].sum(axis=1) - e_new[pick].sum(axis=1)) / y[pick].sum(axis=1)
    return [round(float(v), 4) for v in np.percentile(diff, [2.5, 97.5])]


def main():
    ensure_dirs()
    if not IN_PATH.exists():
        print("[STOP] Run scripts/10_sample_and_join.py first.")
        sys.exit(1)
    df = pd.read_parquet(IN_PATH)
    rng = np.random.default_rng(SEED)

    sales = np.stack(df["hours_sale"].to_numpy())[:, OPEN].astype(float)
    oos = np.stack(df["hours_stock_status"].to_numpy())[:, OPEN].astype(int)
    day = (df["dt"] - df["dt"].min()).dt.days.to_numpy()      # 0 = first day
    series = df.groupby(["store_id", "product_id"]).ngroup().to_numpy()
    cat = df.groupby("third_category_id").ngroup().to_numpy()
    cat_of_series = pd.Series(cat).groupby(series).first().to_numpy()
    store = df["store_id"].to_numpy()
    clean = oos.sum(axis=1) == 0

    first_hours, one_block, evening = real_stockout_shape(oos[~clean & (day < LEARN_END)])

    # --- validation ---------------------------------------------------
    share, usual = learn(sales, series, cat, cat_of_series, clean & (day < LEARN_END))
    tune_mask = clean & (day >= LEARN_END) & (day < TUNE_END)
    test_mask = clean & (day >= TUNE_END) & (day < FIT_END)

    trial, _ = make_trial(sales, series, tune_mask, "evening", first_hours, share, usual, rng)
    tuning = {k: wape(trial["true"], stable(trial["recorded"], trial["a"], trial["usual"], k)) for k in K_GRID}
    k = min(tuning, key=tuning.get)

    validation = {}
    for kind in ("random", "evening"):
        t, keep = make_trial(sales, series, test_mask, kind, first_hours, share, usual, rng)
        preds = {"no correction": t["recorded"],
                 "simple share": simple(t["recorded"], t["a"], t["usual"]),
                 "stable share": stable(t["recorded"], t["a"], t["usual"], k),
                 "usual demand only": t["usual"]}
        res = {m: {"wape": round(wape(t["true"], p), 4), "bias": round(bias(t["true"], p), 4)}
               for m, p in preds.items()}
        res["days_tested"] = int(len(t["true"]))
        st = store[test_mask][keep]
        res["wape_reduction_vs_no_correction_95ci"] = store_bootstrap(
            t["true"], preds["no correction"], preds["stable share"], st, rng)
        res["wape_reduction_vs_simple_95ci"] = store_bootstrap(
            t["true"], preds["simple share"], preds["stable share"], st, rng)
        validation[kind] = res

    # --- final correction: learn from days 1-62, apply to stockout days ---
    share, usual = learn(sales, series, cat, cat_of_series, clean & (day < FIT_END))
    a = (share[series] * (1 - oos)).sum(axis=1)
    open_sales = sales.sum(axis=1)
    night_sales = df["sale_amount"].to_numpy() - open_sales
    corrected = np.where(clean, open_sales, stable(open_sales, a, usual[series], k)) + night_sales

    out = df.drop(columns=["hours_sale", "hours_stock_status"]).copy()
    out["demand_corrected"] = corrected
    out["available_share"] = np.where(clean, 1.0, a)
    out["stockout_day"] = (~clean).astype(int)

    rec, so = out["sale_amount"].to_numpy(), ~clean
    checks = {
        "never_below_recorded": bool((corrected >= rec - 1e-9).all()),
        "clean_days_unchanged": bool(np.allclose(corrected[clean], rec[clean])),
        "no_missing_values": bool(np.isfinite(corrected).all()),
        "stockout_flag_matches_dataset": bool((out["stockout_day"] == (df["stock_hour6_22_cnt"] > 0)).all()),
        "rows_unchanged": len(out) == len(df),
    }
    ok = all(checks.values())
    tr = (df["split"] == "train").to_numpy()
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "overall_status": "PASS" if ok else "FAIL",
        "real_stockouts": {"single_block_share": round(one_block, 4), "block_until_close_share": round(evening, 4)},
        "chosen_k": k, "tuning_wape": {str(x): round(v, 4) for x, v in tuning.items()},
        "validation": validation,
        "effect_on_train": {
            "stockout_day_share": round(float(so[tr].mean()), 4),
            "recorded_mean_on_stockout_days": round(float(rec[tr & so].mean()), 4),
            "corrected_mean_on_stockout_days": round(float(corrected[tr & so].mean()), 4),
            "recorded_mean_on_clean_days": round(float(rec[tr & clean].mean()), 4),
            "total_demand_increase": round(float(corrected[tr].sum() / rec[tr].sum() - 1), 4)},
        "checks": checks,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not ok:
        print("[VALIDATION FAILED] Nothing saved.", json.dumps(checks, indent=2))
        sys.exit(1)
    out.to_parquet(OUT_PATH, index=False)

    print("=== CENSORED DEMAND CORRECTION ===")
    print(f"Real stockouts: {one_block:.1%} are one continuous block, {evening:.1%} last until closing time")
    print(f"Chosen k: {k}")
    for kind, title in (("random", "Test A: random 10% of hours hidden"), ("evening", "Test B: realistic evening sell-out")):
        r = validation[kind]
        print(f"\n{title} ({r['days_tested']:,} days)")
        for m in ("no correction", "simple share", "stable share", "usual demand only"):
            print(f"  {m:20s} WAPE {r[m]['wape']:.2%}   bias {r[m]['bias']:+.2%}")
        print(f"  WAPE cut, stable vs none   95% CI {r['wape_reduction_vs_no_correction_95ci']}")
        print(f"  WAPE cut, stable vs simple 95% CI {r['wape_reduction_vs_simple_95ci']}")
    e = report["effect_on_train"]
    print(f"\nStockout days: recorded {e['recorded_mean_on_stockout_days']} -> corrected "
          f"{e['corrected_mean_on_stockout_days']} (normal days {e['recorded_mean_on_clean_days']})")
    print(f"Total training demand after correction: +{e['total_demand_increase']:.1%}")
    for name, passed in checks.items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    print(f"\nSaved:\n  {OUT_PATH}\n  {REPORT_PATH}\n\nOverall status: PASS")


if __name__ == "__main__":
    main()