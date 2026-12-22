"""
Assistant for the dashboard. It EXPLAINS model outputs and decides nothing.

Every explanation is built from a small set of facts (forecast, risk, reasons).
If Ollama (a free AI model that runs on this computer) is available, it rewrites
the facts in friendlier words. Its text is only shown when every number in it
matches the facts. Otherwise the plain version is shown.

Check 50 explanations:  python assistant.py
"""

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import xgboost as xgb

ROOT = Path(__file__).resolve().parent
MODELS, PROCESSED = ROOT / "results" / "models", ROOT / "data" / "processed"
OLLAMA = "http://localhost:11434"
BREAK_EVEN = 1.43      # from script 15: above this, corrected demand is cheaper

REASONS = {   # feature: (words when it raises risk, words when it lowers risk)
    "oos_hours_lag1": ("it was out of stock for {v:.0f} hours yesterday", "it was out of stock for only {v:.0f} hours yesterday"),
    "oos_days14": ("it ran out on {v:.0%} of the last 14 days", "it ran out on only {v:.0%} of the last 14 days"),
    "oos_days7": ("it ran out on {v:.0%} of the last 7 days", "it ran out on only {v:.0%} of the last 7 days"),
    "rec_lag1": ("sales yesterday were {v:.1f}", "sales yesterday were {v:.1f}"),
    "discount": ("it is sold at {v:.0%} of the normal price", "it is sold at {v:.0%} of the normal price"),
    "store_oos_lag1": ("{v:.0%} of products in this store ran out yesterday", "only {v:.0%} of products in this store ran out yesterday"),
    "rec_mean7": ("average sales over 7 days are {v:.1f}", "average sales over 7 days are {v:.1f}"),
}


def load_week():
    """Forecasts, risks and reasons for the 7 unseen test days."""
    demand = pd.read_parquet(MODELS / "final_demand_predictions.parquet")
    risk = pd.read_parquet(MODELS / "final_stockout_predictions.parquet")
    saved = joblib.load(MODELS / "stockout_model.joblib")
    feats = saved["features"]
    keys = ["store_id", "product_id", "dt"]
    df = pd.read_parquet(PROCESSED / "model_features.parquet", filters=[("split", "==", "eval")])
    df = df[list(dict.fromkeys(keys + ["city_id"] + feats))].merge(
        demand[keys + ["XGBoost", "XGBoost (corrected)", "sale_amount", "stockout_day"]], on=keys, validate="one_to_one")
    df = df.merge(risk[keys + [saved["name"]]].rename(columns={saved["name"]: "risk"}), on=keys, validate="one_to_one")
    df = df.rename(columns={"XGBoost": "forecast_recorded", "XGBoost (corrected)": "forecast_corrected"})
    push = saved["model"].get_booster().predict(xgb.DMatrix(df[feats]), pred_contribs=True)[:, :-1]
    return df, pd.DataFrame(push, columns=feats, index=df.index)


def facts_for(row, push, order):
    """The only information the assistant may use for one product."""
    p = push[[c for c in REASONS if c in push.index]]
    up = [REASONS[f][0].format(v=row[f]) for f in p.sort_values(ascending=False).index[:3] if p[f] > 0.02]
    down = [REASONS[f][1].format(v=row[f]) for f in p.sort_values().index[:2] if p[f] < -0.02]
    return {"product": int(row.product_id), "risk": f"{row.risk:.0%}", "order": f"{order:.1f}", "raises": up, "lowers": down}


def join(parts):
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def plain_text(f):
    level = int(f["risk"].rstrip("%"))
    word = "high" if level >= 60 else "medium" if level >= 35 else "low"
    text = f"Product {f['product']} has a {word} chance of running out ({f['risk']}). The suggested order is {f['order']}."
    if f["raises"]:
        text += " The model sees more risk because " + join(f["raises"]) + "."
    if f["lowers"]:
        text += " It sees less risk because " + join(f["lowers"]) + "."
    return text + " This is a suggestion. The manager decides."


def numbers(text):
    return sorted(float(x) for x in re.findall(r"\d+(?:\.\d+)?", text))


def numbers_match(text, f):
    """True if every number in the text is one of the facts."""
    allowed = numbers(plain_text(f))
    return bool(text) and all(any(abs(n - a) < 1e-9 for a in allowed) for n in numbers(text))


def ollama_model():
    try:
        found = requests.get(f"{OLLAMA}/api/tags", timeout=2).json().get("models", [])
        return found[0]["name"] if found else None
    except (requests.RequestException, ValueError):
        return None


def explain(f, model=None):
    """Return (text, source). The AI version is used only if its numbers are right."""
    plain = plain_text(f)
    if model:
        prompt = ("Rewrite this note for a busy store manager in at most 3 short sentences. Keep every number exactly "
                  "as written. Do not add numbers, causes or advice.\n\n" + plain)
        try:
            r = requests.post(f"{OLLAMA}/api/generate", timeout=90,
                              json={"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0}})
            text = r.json().get("response", "").strip()
            if numbers_match(text, f) and f["risk"] in text and f["order"] in text:
                return text, "AI wording, numbers checked"
        except (requests.RequestException, ValueError):
            pass
    return plain, "Plain wording"


def main():
    df, push = load_week()
    model = ollama_model()
    rows = df.sample(50, random_state=42)
    ok, ai = 0, 0
    for i, row in rows.iterrows():
        f = facts_for(row, push.loc[i], row.forecast_corrected)
        text, source = explain(f, model)
        # independent check against the data, not against the text builder
        truth = [row.product_id, round(row.risk * 100), round(row.forecast_corrected, 1), 7, 14]
        for c in REASONS:
            v = float(row[c])
            truth += [round(v), round(v, 1), round(v * 100)]
        ok += all(any(abs(n - t) < 0.051 or (n == int(n) and abs(n - t) <= 0.5) for t in truth) for n in numbers(text))
        ai += source.startswith("AI")
    report = {"explanations": 50, "all_numbers_match_data": ok, "share": ok / 50, "ai_model": model, "ai_wording_used": ai}
    (MODELS / "assistant_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"AI model: {model or 'none found, plain wording used'}")
    print(f"Explanations where every number matches the data: {ok}/50 (target 95%)")
    print(f"AI wording used: {ai}/50\nExample: {text}")


if __name__ == "__main__":
    main()
