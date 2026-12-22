"""
Phase L - What drives stockouts (RQ2), what errors cost, and all figures

SHAP: how much each feature pushes the stockout prediction up or down. The
  model is retrained for each of the 4 CV windows to see if the ranking is stable.
Cost: a unit of missed demand costs r, a unit over-ordered costs 1, for
  r = 1, 2, 3. Normal days are the fair part, because real demand is known.
  On stockout days only the PROVEN shortage (forecast below recorded sales)
  can be counted. Costs are relative units, not money.
  "XGBoost + buffer" raises every recorded-sales forecast by one fixed
  percentage, to check if correction is better than a simple safety margin.

Outputs: results/models/drivers_and_cost.json, results/figures/*.png
Run:     python scripts/15_explain_and_cost.py
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from config.paths import PROCESSED_DIR, RESULTS_DIR, VALIDATION_DIR

MODELS, FIGS = RESULTS_DIR / "models", RESULTS_DIR / "figures"
WINDOWS = [(63, 69), (70, 76), (77, 83), (84, 90)]
RATIOS = [1, 2, 3]
BLUE, ORANGE, GREY = "#2A6F97", "#D9822B", "#9AA5AE"
NAMES = {
    "oos_days14": "Stockout days, last 14 days", "oos_days7": "Stockout days, last 7 days",
    "oos_hours_lag1": "Stockout hours yesterday", "oos_hours_lag7": "Stockout hours a week ago",
    "store_oos_lag1": "Store stockout rate yesterday", "discount": "Price level (1 = no discount)",
    "discount_change": "Discount change from yesterday", "activity_flag": "Promotion activity",
    "rec_lag1": "Sales yesterday", "rec_lag2": "Sales two days ago", "rec_lag7": "Sales a week ago",
    "rec_lag14": "Sales two weeks ago", "rec_mean7": "Average sales, 7 days", "rec_mean14": "Average sales, 14 days",
    "rec_mean28": "Average sales, 28 days", "rec_std7": "Sales variability, 7 days",
    "rec_same_weekday_mean": "Average sales, same weekday", "rec_product_lag1": "Product sales yesterday, all stores",
    "weekday": "Day of week", "weekend": "Weekend", "holiday_flag": "Holiday", "city_id": "City",
    "management_group_id": "Management group", "first_category_id": "Category level 1",
    "second_category_id": "Category level 2", "third_category_id": "Category level 3",
    "precpt_lag1": "Rain yesterday", "avg_temperature_lag1": "Temperature yesterday",
    "avg_humidity_lag1": "Humidity yesterday", "avg_wind_level_lag1": "Wind yesterday"}
CODES = {"city_id", "management_group_id", "first_category_id", "second_category_id", "third_category_id", "weekday"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGS / name, dpi=300)
    plt.close(fig)


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    res = json.loads((MODELS / "model_results.json").read_text(encoding="utf-8"))
    feats = res["features"]["recorded"]
    df = pd.read_parquet(PROCESSED_DIR / "model_features.parquet")

    # --- 1. SHAP, once per window -------------------------------------------
    imp, all_x, all_sv = [], [], []
    for lo, hi in WINDOWS:
        tr, te = df[df.day < lo], df[(df.day >= lo) & (df.day <= hi)].sample(3000, random_state=42)
        m = XGBClassifier(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=20, n_jobs=-1,
                          random_state=42, eval_metric="logloss", **res["chosen_settings"]["clf"]["XGBoost"])
        m.fit(tr[feats], tr.stockout_day)
        sv = shap.TreeExplainer(m).shap_values(te[feats])
        imp.append(np.abs(sv).mean(axis=0))
        all_x.append(te[feats]); all_sv.append(sv)
        print(f"SHAP window {lo}-{hi} done")
    imp = pd.DataFrame(imp, columns=feats, index=[f"{a}-{b}" for a, b in WINDOWS])
    X, SV = pd.concat(all_x), np.vstack(all_sv)
    top = imp.mean().sort_values(ascending=False)
    direction = {f: ("n/a" if f in CODES else "raises risk" if np.corrcoef(X[f].rank(), SV[:, i])[0, 1] > 0 else "lowers risk")
                 for i, f in enumerate(feats)}
    top5 = [set(r.nlargest(5).index) for _, r in imp.iterrows()]
    stable = sorted(set.intersection(*top5))
    drivers = [{"feature": f, "name": NAMES.get(f, f), "mean_abs_shap": round(float(top[f]), 4),
                "when_higher": direction[f]} for f in top.index[:12]]

    # --- 2. cost -------------------------------------------------------------
    d = pd.read_parquet(MODELS / "cv_demand_predictions.parquet")
    clean, so = d[d.stockout_day == 0], d[d.stockout_day == 1]
    uplift = float(d["XGBoost (corrected)"].sum() / d["XGBoost"].sum())
    policies = {"Moving average": d["Moving average"], "XGBoost": d["XGBoost"],
                "XGBoost + buffer": d["XGBoost"] * uplift, "XGBoost (corrected)": d["XGBoost (corrected)"]}
    cost, parts = {}, {}
    for name, p in policies.items():
        e = p[clean.index] - clean.sale_amount
        miss, waste = float((-e).clip(lower=0).sum()), float(e.clip(lower=0).sum())
        proven = float((so.sale_amount - p[so.index]).clip(lower=0).sum())
        parts[name] = (miss, waste, proven)
        cost[name] = {"missed_units": round(miss, 1), "excess_units": round(waste, 1), "proven_shortage_on_stockout_days": round(proven, 1),
                      **{f"normal_days_{r}to1": round((r * miss + waste) / len(clean), 4) for r in RATIOS},
                      **{f"incl_proven_shortage_{r}to1": round((r * (miss + proven) + waste) / len(d), 4) for r in RATIOS}}
    a, b = parts["XGBoost"], parts["XGBoost (corrected)"]
    breakeven = (b[1] - a[1]) / (a[0] - b[0])
    report = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "drivers": drivers,
              "in_top5_of_every_window": [NAMES.get(f, f) for f in stable],
              "shap_by_window": {k: {f: round(float(v), 4) for f, v in r.items()} for k, r in imp.iterrows()},
              "buffer_percent": round(100 * (uplift - 1), 1), "cost": cost, "breakeven_ratio_normal_days": round(breakeven, 2)}
    (MODELS / "drivers_and_cost.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # --- 3. figures ------------------------------------------------------------
    v = json.loads((VALIDATION_DIR / "demand_correction_report.json").read_text(encoding="utf-8"))["validation"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ms = ["no correction", "simple share", "stable share"]
    for i, (k, lab, c) in enumerate([("random", "Random 10% of hours hidden", GREY), ("evening", "Realistic evening sell-out", BLUE)]):
        bars = ax.bar(np.arange(3) + (i - 0.5) * 0.38, [100 * v[k][m]["wape"] for m in ms], 0.36, label=lab, color=c)
        ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=9)
    ax.set_xticks(range(3), ["No correction", "Simple share", "Stable share (used)"]); ax.set_ylabel("WAPE against true demand (%)"); ax.legend(frameon=False)
    save(fig, "fig1_correction_validation.png")

    ms = ["Seasonal naive", "Moving average", "Random Forest", "LightGBM", "XGBoost"]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for i, (key, lab, c) in enumerate([("cv_demand", "Cross-validation, 28 days", BLUE), ("final_demand", "Final test, 7 days", ORANGE)]):
        bars = ax.barh(np.arange(5) + (i - 0.5) * 0.38, [100 * res[key][m]["WAPE"] for m in ms], 0.36, label=lab, color=c)
        ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=9)
    ax.set_yticks(range(5), ms); ax.invert_yaxis(); ax.set_xlabel("WAPE on stockout-free days (%), lower is better"); ax.set_xlim(0, 50); ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
    save(fig, "fig2_forecast_accuracy.png")

    h = json.loads((MODELS / "h3_explanation.json").read_text(encoding="utf-8"))["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=True)
    for ax, (k, t) in zip(axes, [("normal_days_only", "Scored on normal days only"), ("all_days", "Scored on all days")]):
        for i, (m, c) in enumerate([("recorded", GREY), ("corrected", BLUE)]):
            bars = ax.bar(np.arange(3) + (i - 0.5) * 0.38, [100 * h[x][k][f"{m}_WAPE"] for x in h], 0.36, label=f"Trained on {m} demand", color=c)
            ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=9)
        ax.set_xticks(range(3), ["Strong", "Medium", "Weak"]); ax.set_title(t, fontsize=10); ax.set_xlabel("Link between stockouts and demand")
    axes[0].set_ylabel("WAPE against true demand (%)"); axes[0].set_ylim(0, 70); axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    save(fig, "fig3_h3_explanation.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    t = drivers[:10][::-1]
    col = {"raises risk": ORANGE, "lowers risk": BLUE, "n/a": GREY}
    ax.barh([x["name"] for x in t], [x["mean_abs_shap"] for x in t], color=[col[x["when_higher"]] for x in t])
    for lab, c in (("Higher value raises risk", ORANGE), ("Higher value lowers risk", BLUE), ("Category, no direction", GREY)):
        ax.bar(0, 0, color=c, label=lab)
    ax.set_xlabel("Average effect on the stockout prediction (mean |SHAP|)"); ax.set_xlim(left=0); ax.legend(frameon=False, loc="lower right", fontsize=9)
    save(fig, "fig4_stockout_drivers.png")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, (m, c) in enumerate([("Moving average", GREY), ("XGBoost", ORANGE), ("XGBoost (corrected)", BLUE)]):
        bars = ax.bar(np.arange(3) + (i - 1) * 0.27, [cost[m][f"normal_days_{r}to1"] for r in RATIOS], 0.25, label=m, color=c)
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    ax.set_xticks(range(3), [f"{r}:1" for r in RATIOS]); ax.set_xlabel("Cost of a missed sale : cost of an unsold unit"); ax.set_ylabel("Relative cost per product-day"); ax.legend(frameon=False)
    save(fig, "fig5_cost.png")

    print("\n=== STOCKOUT DRIVERS (RQ2) ===")
    for x in drivers[:10]:
        print(f"  {x['name']:38s} {x['mean_abs_shap']:.3f}  {x['when_higher']}")
    print("In the top 5 of every window:", ", ".join(report["in_top5_of_every_window"]))
    print("\n=== RELATIVE COST PER PRODUCT-DAY ===")
    print(pd.DataFrame(cost).T.filter(like="to1").to_string())
    print(f"Buffer used: +{report['buffer_percent']}%")
    print(f"On normal days corrected demand becomes cheaper when a missed sale costs more than {breakeven:.2f}x an unsold unit")
    print(f"\nFigures saved in {FIGS}")


if __name__ == "__main__":
    main()