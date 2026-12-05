import json

import numpy as np
import pandas as pd

from phantom.config import Config
from phantom.features import _run_length
from phantom.pipeline import run
from phantom.simulate import make_sample_data, simulate_inventory


def test_run_length_resets():
    flag = pd.Series([True, True, False, True, True, True])
    sid = pd.Series([0, 0, 0, 0, 1, 1])
    assert _run_length(flag, sid).tolist() == [1, 2, 0, 1, 1, 2]


def test_phantom_event_freezes_record():
    rng = np.random.default_rng(0)
    sim = simulate_inventory(np.full(400, 3), rng, phantom_rate=0.05)
    ph = sim["is_phantom"] == 1
    assert ph.any()
    assert (sim["units_sold"][ph] == 0).all()     # nothing sells during a phantom event
    assert (sim["on_hand"][ph] > 0).all()         # but the system still shows stock


def test_end_to_end(tmp_path):
    data = make_sample_data(tmp_path / "data", n_stores=3, n_skus=60, n_days=240, seed=1)
    out = tmp_path / "out"
    report = run(data, out, Config())

    alerts = pd.read_csv(out / "alerts_all_days.csv")
    per_day = alerts.groupby(["store_id", "date"]).size()
    assert per_day.max() <= 20                     # respects the daily budget
    assert alerts["reason"].str.len().min() > 20   # every alert has a reason
    assert json.loads((out / "metrics.json").read_text())["rows"] == report["rows"]
    assert report["precision_at_20"] > report["phantom_row_share"]  # better than random


def test_m5_converter_on_tiny_fake_files(tmp_path):
    """Checks the M5 converter with a 2-item, 120-day file in the real M5 layout."""
    from phantom.m5 import convert_m5
    rng = np.random.default_rng(3)
    days = [f"d_{i}" for i in range(1, 121)]
    rows = []
    for item in ("FOODS_1_001", "HOBBIES_1_002"):
        r = {"id": f"{item}_CA_1_evaluation", "item_id": item, "dept_id": "X", "cat_id": "X",
             "store_id": "CA_1", "state_id": "CA"}
        r.update(dict(zip(days, rng.poisson(2, len(days)))))
        rows.append(r)
    m5 = tmp_path / "m5"
    m5.mkdir()
    pd.DataFrame(rows).to_csv(m5 / "sales_train_evaluation.csv", index=False)
    pd.DataFrame({"d": days, "date": pd.date_range("2016-01-01", periods=120).astype(str),
                  "wm_yr_wk": 1, "event_name_1": None}).to_csv(m5 / "calendar.csv", index=False)
    pd.DataFrame({"store_id": "CA_1", "item_id": ["FOODS_1_001", "HOBBIES_1_002"],
                  "wm_yr_wk": 1, "sell_price": [2.5, 9.0]}).to_csv(m5 / "sell_prices.csv", index=False)
    out = convert_m5(m5, tmp_path / "conv", stores=("CA_1",), last_days=100)
    inv = pd.read_csv(out / "inventory.csv")
    assert len(inv) == 200 and set(inv.columns) == {"date", "store_id", "sku_id", "on_hand"}
