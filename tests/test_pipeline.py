"""Core checks. Run from the project folder:  python -m pytest -q"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s09, s10 = load("09_build_gdelt_daily_features"), load("10_sample_and_join")
s11, s12 = load("11_correct_censored_demand"), load("12_build_features")


def test_earthquake_is_not_weather_news():
    assert not s09.in_group({"NATURAL_DISASTER_EARTHQUAKE"}, "weather")
    assert s09.in_group({"NATURAL_DISASTER_FLOOD"}, "weather")


def test_china_filter():
    assert s09.mentions_china("4#Beijing, Beijing, China#CH#CH22#1#39.9#116.4#1#10")
    assert not s09.mentions_china("1#Ukraine#UP#UP##49#32#UP#5")


def test_every_city_gets_a_store():
    stores = pd.DataFrame({"city_id": [0] * 80 + [1] * 15 + [2] * 5, "store_id": range(100)})
    chosen, quota = s10.sample_stores(stores, 20, seed=1)
    assert len(set(chosen)) == 20 and quota.min() >= 1
    assert chosen == s10.sample_stores(stores, 20, seed=1)[0]


def test_correction_formula():
    recorded, share, usual = np.array([6.0]), np.array([0.5]), np.array([12.0])
    assert s11.stable(recorded, share, usual, k=0) == pytest.approx(12)     # same as recorded / share
    assert s11.stable(recorded, np.array([1.0]), usual, k=1) == pytest.approx(6)  # full day in stock: no change
    assert s11.stable(np.array([0.0]), np.array([0.0]), usual, k=1) == pytest.approx(12)  # never in stock: usual demand


def test_error_measures():
    y, p = np.array([10.0, 10.0]), np.array([8.0, 11.0])
    assert s11.wape(y, p) == pytest.approx(0.15)
    assert s11.bias(y, p) == pytest.approx(-0.05)


def test_features_never_see_today_or_later():
    days = pd.date_range("2024-01-01", periods=40)
    df = pd.DataFrame({"store_id": 1, "product_id": 1, "dt": days, "x": np.arange(40.0)})
    changed = df.assign(x=df.x.where(df.index < 30, 999.0))
    a, b = s12.demand_features(df, "x", "f_"), s12.demand_features(changed, "x", "f_")
    pd.testing.assert_frame_equal(a.iloc[:31], b.iloc[:31])
    assert a["f_lag1"].iloc[20] == 19


def test_news_is_one_day_old_and_eval_is_last():
    d = pd.read_parquet(ROOT / "data" / "processed" / "model_base.parquet", columns=["dt", "news_date", "split"])
    assert ((d.dt - d.news_date) == pd.Timedelta(days=1)).all()
    assert d[d.split == "eval"].dt.min() > d[d.split == "train"].dt.max()


def test_saved_reports_passed():
    for name in ("sample_and_join_report", "demand_correction_report", "features_report"):
        r = json.loads((ROOT / "results" / "validation" / f"{name}.json").read_text(encoding="utf-8"))
        assert r["overall_status"] == "PASS"