"""Inventory simulator with injected phantom stock-outs.

Used for two things:
  1. `make_sample_data` builds a small sample dataset in the organiser's format, so the
     pipeline can be run and tested before the official data is available.
  2. `simulate_inventory` is also applied to REAL demand (Walmart M5 sales, see m5.py)
     to inject known phantom events into real sales patterns.

A phantom event: the true shelf stock drops to zero (theft, loss, misplacement) but the
system record keeps its last value. Sales go to zero, the record never moves, so no
reorder is triggered. The event ends when a cycle count corrects the record.
"""

from pathlib import Path

import numpy as np
import pandas as pd


def simulate_inventory(demand: np.ndarray, rng: np.random.Generator,
                       phantom_rate: float = 0.0012, min_gap: int = 30,
                       count_after=(10, 45)) -> dict:
    """Run one store-SKU through time.

    demand        customer demand per day (what would sell if the shelf had stock)
    phantom_rate  daily chance a phantom event starts while stock is positive
    Returns arrays: units_sold, on_hand (system record), is_phantom (label).
    """
    n = len(demand)
    avg = max(demand.mean(), 0.05)
    reorder_point = max(2, int(np.ceil(avg * 5)))
    order_qty = max(4, int(np.ceil(avg * 14)))
    lead_time = 2

    true_stock = system = order_qty
    pipeline = {}  # arrival day -> qty
    sold = np.zeros(n, dtype=int)
    rec = np.zeros(n, dtype=int)
    label = np.zeros(n, dtype=int)
    phantom_until = -1
    last_event_end = -min_gap

    for t in range(n):
        if t in pipeline:
            q = pipeline.pop(t)
            true_stock += q
            system += q

        in_phantom = t < phantom_until
        if t == phantom_until:  # cycle count corrects the record
            system = true_stock
        if (not in_phantom and system > 0 and t - last_event_end >= min_gap
                and rng.random() < phantom_rate):
            true_stock = 0                      # units lost, record unchanged
            phantom_until = t + int(rng.integers(*count_after))
            last_event_end = phantom_until
            in_phantom = True

        s = int(min(demand[t], true_stock))
        true_stock -= s
        system -= s
        sold[t] = s
        rec[t] = system
        label[t] = int(in_phantom and system > 0 and true_stock == 0)

        if not in_phantom and system <= reorder_point and not pipeline:
            pipeline[t + lead_time] = order_qty

    return {"units_sold": sold, "on_hand": rec, "is_phantom": label}


def make_sample_data(out_dir: str | Path, n_stores: int = 6, n_skus: int = 150,
                     n_days: int = 365, seed: int = 7) -> Path:
    """Write sample CSVs (same format as the organiser data) to out_dir."""
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")

    stores = pd.DataFrame({
        "store_id": [f"S{i:02d}" for i in range(1, n_stores + 1)],
        "size_sqft": rng.integers(4000, 30000, n_stores),
        "format": rng.choice(["hyper", "super", "express"], n_stores),
        "city_tier": rng.integers(1, 4, n_stores),
    })
    categories = ["apparel", "grocery", "home", "personal_care", "electronics"]
    skus = pd.DataFrame({
        "sku_id": [f"SKU{i:04d}" for i in range(1, n_skus + 1)],
        "category": rng.choice(categories, n_skus),
        "price": rng.choice([49, 99, 149, 199, 299, 499, 799, 1299], n_skus),
    })
    # About 40% slow movers, as in real retail.
    base_rate = np.where(rng.random(n_skus) < 0.4,
                         rng.uniform(0.05, 0.4, n_skus), rng.lognormal(0.8, 0.6, n_skus))
    dow_shape = np.array([0.9, 0.85, 0.9, 0.95, 1.1, 1.3, 1.2])
    season = 1 + 0.15 * np.sin(2 * np.pi * np.arange(n_days) / 365)

    promo_rows, delisted = [], set(rng.choice(n_skus, max(1, n_skus // 50), replace=False))
    promo_mask = np.zeros((n_skus, n_days), dtype=bool)
    for k in range(n_skus):
        for _ in range(rng.integers(0, 4)):
            start = rng.integers(0, n_days - 7)
            promo_mask[k, start:start + 7] = True
        for t in np.where(promo_mask[k])[0]:
            promo_rows.append((dates[t], skus.sku_id[k], 1))
    delist_day = {k: int(rng.integers(n_days // 2, n_days - 20)) for k in delisted}

    sales_rows, inv_rows, lab_rows = [], [], []
    for si, store in enumerate(stores.store_id):
        store_mult = 0.6 + stores.size_sqft[si] / 30000
        for k in range(n_skus):
            lam = base_rate[k] * store_mult * dow_shape[dates.dayofweek] * season
            lam = np.where(promo_mask[k], lam * 2.0, lam)
            if k in delisted:
                lam[delist_day[k]:] = 0.0
            demand = rng.poisson(lam)
            sim = simulate_inventory(demand, rng)
            sku = skus.sku_id[k]
            sales_rows.append(pd.DataFrame({"date": dates, "store_id": store, "sku_id": sku,
                                            "units_sold": sim["units_sold"]}))
            inv_rows.append(pd.DataFrame({"date": dates, "store_id": store, "sku_id": sku,
                                          "on_hand": sim["on_hand"]}))
            lab_rows.append(pd.DataFrame({"date": dates, "store_id": store, "sku_id": sku,
                                          "is_phantom": sim["is_phantom"]}))

    pd.concat(sales_rows).to_csv(out / "sales.csv", index=False)
    pd.concat(inv_rows).to_csv(out / "inventory.csv", index=False)
    labels = pd.concat(lab_rows)
    labels[labels.is_phantom == 1].to_csv(out / "labels.csv", index=False)
    pd.DataFrame(promo_rows, columns=["date", "sku_id", "promo"]).to_csv(
        out / "promotions.csv", index=False)
    stores.to_csv(out / "stores.csv", index=False)
    skus.to_csv(out / "skus.csv", index=False)
    return out
