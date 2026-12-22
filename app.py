"""
Store replenishment dashboard

Run:  streamlit run app.py     then open http://localhost:8501
"""

import json
from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st

import assistant as a

DECISIONS = a.ROOT / "results" / "decisions.csv"
st.set_page_config(page_title="Fresh food replenishment", layout="wide")


@st.cache_data
def week():
    return a.load_week()


@st.cache_data
def report(name):
    return json.loads((a.MODELS / name).read_text(encoding="utf-8"))


missing = [f for f in ("final_demand_predictions.parquet", "stockout_model.joblib", "drivers_and_cost.json") if not (a.MODELS / f).exists()]
if missing:
    st.error("Run scripts 12, 13 and 15 first. Missing: " + ", ".join(missing))
    st.stop()

df, push = week()
st.title("Fresh food replenishment")
st.caption("Next-day stockout risk and order suggestions for 26 June to 2 July 2024, a week the models never saw in training. "
           "Quantities use the dataset's own scaled units.")

with st.sidebar:
    st.header("Choose")
    store = st.selectbox("Store", sorted(df.store_id.unique()))
    day = st.selectbox("Day", sorted(df.dt.unique()), format_func=lambda d: pd.Timestamp(d).strftime("%a %d %B"))
    ratio = st.slider("A missed sale costs how many times an unsold item?", 1.0, 3.0, 2.0, 0.1)
    corrected = ratio > a.BREAK_EVEN
    st.info(f"Forecast used: **{'corrected demand' if corrected else 'recorded sales'}**. In our tests, corrected demand "
            f"was cheaper when a missed sale costs more than {a.BREAK_EVEN} times an unsold item.")

view = df[(df.store_id == store) & (df.dt == day)].copy()
view["suggested"] = view["forecast_corrected" if corrected else "forecast_recorded"].astype(float).round(1)
view = view.sort_values("risk", ascending=False)
orders, why, results = st.tabs(["Orders to approve", "Why this product?", "Project results"])

with orders:
    c = st.columns(3)
    c[0].metric("Products", len(view))
    c[1].metric("High stockout risk (60% or more)", int((view.risk >= 0.6).sum()))
    c[2].metric("Total suggested order", f"{view.suggested.sum():.1f}")
    table = pd.DataFrame({"Approve": False, "Product": view.product_id, "Stockout risk": view.risk * 100,
                          "Suggested order": view.suggested, "Final order": view.suggested + 0.0,
                          "Sales yesterday": view.rec_lag1, "Stockout hours yesterday": view.oos_hours_lag1.astype(int)})
    edited = st.data_editor(
        table, hide_index=True, width="stretch", key=f"{store}-{day}-{corrected}",
        disabled=[x for x in table.columns if x not in ("Approve", "Final order")],
        column_config={"Stockout risk": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
                       "Final order": st.column_config.NumberColumn(min_value=0.0, step=0.01, format="%.1f"),
                       "Suggested order": st.column_config.NumberColumn(format="%.1f"),
                       "Sales yesterday": st.column_config.NumberColumn(format="%.1f")})
    chosen = edited[edited.Approve]
    st.write(f"**{len(chosen)}** of {len(edited)} orders approved. Nothing is saved until you approve it.")
    if st.button("Save approved orders", type="primary", disabled=chosen.empty):
        out = chosen.drop(columns="Approve").assign(Store=store, Day=pd.Timestamp(day).date(), Changed=chosen["Final order"] != chosen["Suggested order"],
                                                    Saved=datetime.now().isoformat(timespec="seconds"))
        out.to_csv(DECISIONS, mode="a", header=not DECISIONS.exists(), index=False)
        st.success(f"Saved {len(out)} approved orders to results/decisions.csv")

with why:
    product = st.selectbox("Product (highest risk first)", view.product_id.tolist())
    i = view.index[view.product_id == product][0]
    row = view.loc[i]
    facts = a.facts_for(row, push.loc[i], row.suggested)
    model = a.ollama_model()
    use_ai = st.toggle("Use AI wording", value=False, disabled=model is None,
                       help="Needs Ollama running on this computer. The text is shown only if all its numbers are correct.")
    text, source = a.explain(facts, model if use_ai else None)
    st.markdown(f"> {text}")
    st.caption(source)
    names = {d["feature"]: d["name"] for d in report("drivers_and_cost.json")["drivers"]}
    p = push.loc[i, list(names)].rename(names)
    p = p.reindex(p.abs().sort_values(ascending=False).index[:7])
    st.write("**What pushes the risk up or down** (right raises it, left lowers it)")
    bars = pd.DataFrame({"Reason": p.index, "Effect": p.to_numpy(float), "Direction": ["Raises risk" if v > 0 else "Lowers risk" for v in p]})
    st.altair_chart(alt.Chart(bars).mark_bar().encode(
        x=alt.X("Effect", title="Effect on the prediction"),
        y=alt.Y("Reason", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
        color=alt.Color("Direction", scale=alt.Scale(domain=["Raises risk", "Lowers risk"], range=["#D9822B", "#2A6F97"]), title=None),
    ).properties(height=260))
    with st.expander("What really happened that day"):
        st.write(f"Recorded sales were {row.sale_amount:.1f} and the product "
                 f"{'ran out of stock' if row.stockout_day else 'stayed in stock'}. The models did not see this.")

with results:
    r = report("model_results.json")
    h3 = r["H3"]["by_model"][r["H3"]["main_model"]]
    st.table(pd.DataFrame([
        ["H1: machine learning beats simple forecasts", f"Error {r['H1']['wape_new']:.1%} vs {r['H1']['wape_old']:.1%}", r["H1"]["supported"]],
        ["H2: machine learning predicts stockouts better than logistic regression", f"PR-AUC {r['H2']['pr_auc_new']:.3f} vs {r['H2']['pr_auc_old']:.3f}", r["H2"]["supported"]],
        ["H3: training on corrected demand improves accuracy", f"Error {h3['wape_new']:.1%} vs {h3['wape_old']:.1%}", r["H3"]["supported"]],
    ], columns=["Hypothesis", "Result", "Supported"]).assign(Supported=lambda x: x.Supported.map({True: "Yes", False: "No"})).set_index("Hypothesis"))
    figs = {"fig1_correction_validation.png": "How well hidden demand is recovered", "fig2_forecast_accuracy.png": "Forecast accuracy",
            "fig3_h3_explanation.png": "Why H3 was not supported (extra experiment)", "fig4_stockout_drivers.png": "What drives stockouts",
            "fig5_cost.png": "Cost of forecast errors"}
    cols = st.columns(2)
    for n, (f, title) in enumerate(figs.items()):
        path = a.ROOT / "results" / "figures" / f
        if path.exists():
            cols[n % 2].image(str(path), caption=title)
