"""
Phase J - Train the models and test H1, H2 and H3

Design (day numbers count from 28 March 2024 = day 1):
  tuning        train on days 15-48, choose settings on days 49-62
  CV windows    63-69, 70-76, 77-83, 84-90; train on ALL days before each
  final test    days 91-97 (eval split), used once, trained on days 15-90

Tests:
  H1  best ML model vs best simple baseline, demand, WAPE
  H2  best ML model vs logistic regression, stockouts, PR-AUC
  H3  same model trained on corrected vs recorded demand, WAPE
Demand is scored on days WITHOUT a stockout, because only then do recorded
sales equal real demand. On stockout days recorded sales are a minimum, so
we also report how far each forecast falls below that known minimum.

Extra checks: with vs without news, with vs without same-day promotions.
The main models exclude news because news made the tuning days worse.

Outputs:
  results/models/model_results.json, *_predictions.parquet, *.joblib

Run (about 5 to 15 minutes):
  python scripts/13_train_and_test.py
"""

import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from config.paths import PROCESSED_DIR, RESULTS_DIR, ensure_dirs

warnings.filterwarnings("ignore", message="X does not have valid feature names")
IN_PATH = PROCESSED_DIR / "model_features.parquet"
OUT_DIR = RESULTS_DIR / "models"
SEED, N_BOOT = 42, 1000
TUNE_TRAIN_END, TUNE_END = 48, 62
CV_WINDOWS = [(63, 69), (70, 76), (77, 83), (84, 90)]

IDS = ["city_id", "management_group_id", "first_category_id", "second_category_id", "third_category_id"]
PROMO = ["discount", "discount_change", "activity_flag"]
COMMON = IDS + PROMO + ["holiday_flag", "weekday", "weekend", "oos_hours_lag1", "oos_hours_lag7", "oos_days7",
                        "oos_days14", "store_oos_lag1", "precpt_lag1", "avg_temperature_lag1",
                        "avg_humidity_lag1", "avg_wind_level_lag1"]

REG = {
    "Random Forest": (lambda p: RandomForestRegressor(n_estimators=150, max_samples=0.5, n_jobs=-1, random_state=SEED, **p),
                      [{"min_samples_leaf": l, "max_features": f} for l in (5, 20) for f in (0.33, 0.6)]),
    "XGBoost": (lambda p: XGBRegressor(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                                       n_jobs=-1, random_state=SEED, **p),
                [{"max_depth": d, "n_estimators": n} for d in (4, 7) for n in (150, 300)]),
    "LightGBM": (lambda p: LGBMRegressor(learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                         min_child_samples=50, random_state=SEED, verbose=-1, **p),
                 [{"num_leaves": l, "n_estimators": n} for l in (15, 63) for n in (150, 300)]),
}
CLF = {
    "Random Forest": (lambda p: RandomForestClassifier(n_estimators=150, max_samples=0.5, n_jobs=-1, random_state=SEED, **p),
                      REG["Random Forest"][1]),
    "XGBoost": (lambda p: XGBClassifier(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                                        n_jobs=-1, random_state=SEED, eval_metric="logloss", **p), REG["XGBoost"][1]),
    "LightGBM": (lambda p: LGBMClassifier(learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                          min_child_samples=50, random_state=SEED, verbose=-1, **p), REG["LightGBM"][1]),
}


def logistic(columns):
    cats = [c for c in columns if c in IDS + ["weekday"]]
    nums = [c for c in columns if c not in cats]
    prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cats), ("num", StandardScaler(), nums)])
    return make_pipeline(prep, LogisticRegression(max_iter=2000))


# --- measures ---------------------------------------------------------

def wape(y, p):
    return float(np.abs(y - p).sum() / y.sum())


def demand_scores(df, col, mase_scale):
    clean, so = df[df.stockout_day == 0], df[df.stockout_day == 1]
    y, p = clean.sale_amount, clean[col]
    return {"WAPE": round(wape(y, p), 4), "MASE": round(float(np.abs(y - p).mean() / mase_scale), 4),
            "bias": round(float((p - y).sum() / y.sum()), 4),
            "shortfall_on_stockout_days": round(float((so.sale_amount - so[col]).clip(lower=0).sum() / so.sale_amount.sum()), 4)}


def dm_test(df, new, old):
    """Diebold-Mariano on daily mean absolute errors (Harvey small-sample version)."""
    c = df[df.stockout_day == 0]
    d = ((c.sale_amount - c[new]).abs() - (c.sale_amount - c[old]).abs()).groupby(c.dt).mean()
    n = len(d)
    stat = d.mean() / np.sqrt(d.var(ddof=0) / n) * np.sqrt((n - 1) / n)
    return {"statistic": round(float(stat), 3), "p_value": float(2 * stats.t.sf(abs(stat), n - 1)), "days": n}


def ci_wape(df, new, old):
    """95% CI of WAPE(old) - WAPE(new), resampling whole stores."""
    c = df[df.stockout_day == 0]
    g = pd.DataFrame({"n": (c.sale_amount - c[new]).abs(), "o": (c.sale_amount - c[old]).abs(),
                      "y": c.sale_amount}).groupby(c.store_id).sum().to_numpy()
    pick = np.random.default_rng(SEED).integers(0, len(g), (N_BOOT, len(g)))
    s = g[pick].sum(axis=1)
    return [round(float(v), 4) for v in np.percentile((s[:, 1] - s[:, 0]) / s[:, 2], [2.5, 97.5])]


def ci_prauc(df, new, old):
    rows = list(df.groupby("store_id").indices.values())
    y, a, b = df.stockout_day.to_numpy(), df[new].to_numpy(), df[old].to_numpy()
    rng, out = np.random.default_rng(SEED), []
    for _ in range(300):
        i = np.concatenate([rows[j] for j in rng.integers(0, len(rows), len(rows))])
        out.append(average_precision_score(y[i], a[i]) - average_precision_score(y[i], b[i]))
    return [round(float(v), 4) for v in np.percentile(out, [2.5, 97.5])]


def main():
    ensure_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not IN_PATH.exists():
        print("[STOP] Run scripts/12_build_features.py first.")
        sys.exit(1)
    t0 = time.time()
    df = pd.read_parquet(IN_PATH)
    news = [c for c in df.columns if c.startswith("news_")]
    rec = COMMON + [c for c in df.columns if c.startswith("rec_")]
    cor = COMMON + [c for c in df.columns if c.startswith("cor_")]
    no_promo = [c for c in rec if c not in PROMO]

    # --- tuning ---------------------------------------------------------
    tr, va = df[df.day <= TUNE_TRAIN_END], df[(df.day > TUNE_TRAIN_END) & (df.day <= TUNE_END)]
    va_clean = va[va.stockout_day == 0]
    best, tuning, threshold = {"reg": {}, "clf": {}}, {}, {}
    print("Tuning on days 49-62")
    for name, (make, grid) in REG.items():
        s = [wape(va_clean.sale_amount, make(p).fit(tr[rec], tr.sale_amount).predict(va_clean[rec])) for p in grid]
        best["reg"][name] = grid[int(np.argmin(s))]
        tuning[f"demand {name}"] = round(min(s), 4)
    for name, (make, grid) in CLF.items():
        fits = [make(p).fit(tr[rec], tr.stockout_day).predict_proba(va[rec])[:, 1] for p in grid]
        s = [average_precision_score(va.stockout_day, p) for p in fits]
        best["clf"][name] = grid[int(np.argmax(s))]
        tuning[f"stockout {name}"] = round(max(s), 4)
        threshold[name] = fits[int(np.argmax(s))]
    threshold["Logistic regression"] = logistic(rec).fit(tr[rec], tr.stockout_day).predict_proba(va[rec])[:, 1]
    cuts = np.arange(0.1, 0.9, 0.02)
    threshold = {n: float(cuts[np.argmax([f1_score(va.stockout_day, p >= c) for c in cuts])]) for n, p in threshold.items()}
    lgbm = REG["LightGBM"][0](best["reg"]["LightGBM"])
    news_check = {"without_news": round(wape(va_clean.sale_amount, lgbm.fit(tr[rec], tr.sale_amount).predict(va_clean[rec])), 4),
                  "with_news": round(wape(va_clean.sale_amount, lgbm.fit(tr[rec + news], tr.sale_amount).predict(va_clean[rec + news])), 4)}
    tuning["news on tuning days"] = news_check

    # --- fit and predict one test window ---------------------------------
    def predict(train, test, keep_models=False):
        out = test[["dt", "day", "store_id", "product_id", "sale_amount", "demand_corrected", "stockout_day"]].copy()
        cls, models = out.copy(), {}
        out["Seasonal naive"], out["Moving average"] = test["rec_lag7"], test["rec_mean7"]
        out["Moving average (corrected)"] = test["cor_mean7"]
        for name, (make, _) in REG.items():
            p = best["reg"][name]
            out[name] = make(p).fit(train[rec], train.sale_amount).predict(test[rec])
            m = make(p).fit(train[cor], train.demand_corrected)
            out[f"{name} (corrected)"] = m.predict(test[cor])
            models[f"demand {name}"] = m
        make, p = REG["LightGBM"][0], best["reg"]["LightGBM"]
        out["LightGBM + news"] = make(p).fit(train[rec + news], train.sale_amount).predict(test[rec + news])
        out["LightGBM no promotions"] = make(p).fit(train[no_promo], train.sale_amount).predict(test[no_promo])
        pred_cols = [c for c in out.columns if c.startswith(("Random", "XGB", "Light"))]
        out[pred_cols] = out[pred_cols].clip(lower=0)

        cls["Last 14 days rate"] = test["oos_days14"]
        cls["Logistic regression"] = logistic(rec).fit(train[rec], train.stockout_day).predict_proba(test[rec])[:, 1]
        for name, (make, _) in CLF.items():
            m = make(best["clf"][name]).fit(train[rec], train.stockout_day)
            cls[name] = m.predict_proba(test[rec])[:, 1]
            models[f"stockout {name}"] = m
        make, p = CLF["LightGBM"][0], best["clf"]["LightGBM"]
        cls["LightGBM + news"] = make(p).fit(train[rec + news], train.stockout_day).predict_proba(test[rec + news])[:, 1]
        cls["LightGBM no promotions"] = make(p).fit(train[no_promo], train.stockout_day).predict_proba(test[no_promo])[:, 1]
        return (out, cls, models) if keep_models else (out, cls)

    parts = []
    for i, (a, b) in enumerate(CV_WINDOWS, 1):
        print(f"CV window {i}/4: train to day {a - 1}, test days {a}-{b}")
        parts.append(predict(df[df.day < a], df[(df.day >= a) & (df.day <= b)]))
    demand, stock = (pd.concat(x, ignore_index=True) for x in zip(*parts))
    print("Final test: train to day 90, test days 91-97")
    f_demand, f_stock, models = predict(df[df.split == "train"], df[df.split == "eval"], keep_models=True)

    # --- score ------------------------------------------------------------
    first = df[df.day <= TUNE_END]
    scale = float((first.sale_amount - first.rec_lag7).abs().mean())
    d_models = [c for c in demand.columns[7:]]
    s_models = [c for c in stock.columns[7:]]
    ml = list(REG)

    def score(dem, sto):
        d = {m: demand_scores(dem, m, scale) for m in d_models}
        s = {m: {"PR_AUC": round(average_precision_score(sto.stockout_day, sto[m]), 4),
                 "F1": round(f1_score(sto.stockout_day, sto[m] >= threshold[m]), 4) if m in threshold else None}
             for m in s_models}
        return d, s

    cv_d, cv_s = score(demand, stock)
    fi_d, fi_s = score(f_demand, f_stock)
    best_base = min(["Seasonal naive", "Moving average"], key=lambda m: cv_d[m]["WAPE"])
    best_ml = min(ml, key=lambda m: cv_d[m]["WAPE"])
    best_clf = max(ml, key=lambda m: cv_s[m]["PR_AUC"])

    def compare(new, old):
        r = dm_test(demand, new, old)
        r.update(new=new, old=old, wape_new=cv_d[new]["WAPE"], wape_old=cv_d[old]["WAPE"],
                 wape_cut_95ci=ci_wape(demand, new, old), final_test_wape_new=fi_d[new]["WAPE"], final_test_wape_old=fi_d[old]["WAPE"])
        return r

    h1 = compare(best_ml, best_base)
    h1["supported"] = h1["wape_new"] < h1["wape_old"] and h1["p_value"] < 0.05
    h2 = {"new": best_clf, "old": "Logistic regression", "pr_auc_new": cv_s[best_clf]["PR_AUC"],
          "pr_auc_old": cv_s["Logistic regression"]["PR_AUC"], "gain_95ci": ci_prauc(stock, best_clf, "Logistic regression"),
          "final_test_new": fi_s[best_clf]["PR_AUC"], "final_test_old": fi_s["Logistic regression"]["PR_AUC"]}
    h2["supported"] = h2["gain_95ci"][0] > 0
    h3 = {m: compare(f"{m} (corrected)", m) for m in ml}
    h3_main = h3[best_ml]
    h3_ok = h3_main["wape_new"] < h3_main["wape_old"] and h3_main["p_value"] < 0.05
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "chosen_settings": best, "tuning": tuning, "f1_thresholds": threshold,
        "stockout_base_rate": {"cv": round(float(stock.stockout_day.mean()), 4), "final": round(float(f_stock.stockout_day.mean()), 4)},
        "cv_demand": cv_d, "cv_stockout": cv_s, "final_demand": fi_d, "final_stockout": fi_s,
        "H1": h1, "H2": h2, "H3": {"main_model": best_ml, "supported": h3_ok, "by_model": h3},
        "news": {"demand": compare("LightGBM + news", "LightGBM"),
                 "stockout_pr_auc_change_95ci": ci_prauc(stock, "LightGBM + news", "LightGBM")},
        "no_promotions": compare("LightGBM no promotions", "LightGBM"),
        "features": {"recorded": rec, "corrected": cor, "news": news}, "runtime_minutes": round((time.time() - t0) / 60, 1)}
    report = json.loads(json.dumps(report, default=lambda o: o.item()))
    (OUT_DIR / "model_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, t in (("cv_demand", demand), ("cv_stockout", stock), ("final_demand", f_demand), ("final_stockout", f_stock)):
        t.to_parquet(OUT_DIR / f"{name}_predictions.parquet", index=False)
    joblib.dump({"model": models[f"demand {best_ml}"], "features": cor, "name": best_ml}, OUT_DIR / "demand_model.joblib")
    joblib.dump({"model": models[f"stockout {best_clf}"], "features": rec, "name": best_clf}, OUT_DIR / "stockout_model.joblib")

    for title, d, s in (("CROSS-VALIDATION (28 days)", cv_d, cv_s), ("FINAL TEST (7 unseen days)", fi_d, fi_s)):
        print(f"\n=== {title} ===")
        print(pd.DataFrame(d).T.to_string())
        print(pd.DataFrame(s).T.to_string())
    print("\n=== HYPOTHESES (cross-validation) ===")
    print(f"H1 {h1['new']} vs {h1['old']}: WAPE {h1['wape_new']} vs {h1['wape_old']}, p = {h1['p_value']:.2g}, "
          f"cut 95% CI {h1['wape_cut_95ci']} -> {'SUPPORTED' if h1['supported'] else 'NOT SUPPORTED'}")
    print(f"H2 {best_clf} vs logistic: PR-AUC {h2['pr_auc_new']} vs {h2['pr_auc_old']}, gain 95% CI {h2['gain_95ci']} "
          f"-> {'SUPPORTED' if h2['supported'] else 'NOT SUPPORTED'}")
    print(f"H3 {best_ml} corrected vs recorded: WAPE {h3_main['wape_new']} vs {h3_main['wape_old']}, p = {h3_main['p_value']:.2g}, "
          f"cut 95% CI {h3_main['wape_cut_95ci']} -> {'SUPPORTED' if h3_ok else 'NOT SUPPORTED'}")
    n = report["news"]["demand"]
    print(f"News: WAPE with {n['wape_new']} vs without {n['wape_old']}, p = {n['p_value']:.2g}; "
          f"stockout PR-AUC change 95% CI {report['news']['stockout_pr_auc_change_95ci']}")
    print(f"\nSaved in {OUT_DIR}\nDone in {report['runtime_minutes']} minutes")


if __name__ == "__main__":
    main()