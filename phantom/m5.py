"""Real-data check on the Walmart M5 dataset (Kaggle: m5-forecasting-accuracy).

M5 has real daily unit sales and prices but no inventory column. We therefore run the
inventory simulator on top of the REAL sales series and inject known phantom events, so we
can measure whether the detector finds them inside real-world demand patterns (including
the ~60% zero-sales days typical of real retail).

Download from https://www.kaggle.com/c/m5-forecasting-accuracy/data and put these files
in one folder: sales_train_evaluation.csv, calendar.csv, sell_prices.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .simulate import simulate_inventory


def convert_m5(m5_dir: str | Path, out_dir: str | Path, stores=("CA_1", "TX_1", "WI_1"),
               max_items: int = 400, last_days: int = 365, seed: int = 11) -> Path:
    m5 = Path(m5_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    sales_file = m5 / "sales_train_evaluation.csv"
    if not sales_file.exists():
        sales_file = m5 / "sales_train_validation.csv"
    wide = pd.read_csv(sales_file)
    cal = pd.read_csv(m5 / "calendar.csv", usecols=["d", "date", "wm_yr_wk", "event_name_1"])
    prices = pd.read_csv(m5 / "sell_prices.csv")

    wide = wide[wide["store_id"].isin(stores)]
    items = wide["item_id"].drop_duplicates().sample(
        min(max_items, wide["item_id"].nunique()), random_state=seed)
    wide = wide[wide["item_id"].isin(items)]
    day_cols = [c for c in wide.columns if c.startswith("d_")][-last_days:]
    cal = cal.set_index("d").loc[day_cols].reset_index()
    dates = pd.to_datetime(cal["date"]).to_numpy()

    price = prices.groupby(["store_id", "item_id"])["sell_price"].mean()

    sales_rows, inv_rows, lab_rows = [], [], []
    for row in wide.itertuples(index=False):
        demand = np.asarray([getattr(row, c) for c in day_cols], dtype=int)
        if demand.sum() == 0:
            continue
        sim = simulate_inventory(demand, rng)
        base = {"store_id": row.store_id, "sku_id": row.item_id}
        sales_rows.append(pd.DataFrame({"date": dates, **base, "units_sold": sim["units_sold"]}))
        inv_rows.append(pd.DataFrame({"date": dates, **base, "on_hand": sim["on_hand"]}))
        lab_rows.append(pd.DataFrame({"date": dates, **base, "is_phantom": sim["is_phantom"]}))

    pd.concat(sales_rows).to_csv(out / "sales.csv", index=False)
    pd.concat(inv_rows).to_csv(out / "inventory.csv", index=False)
    lab = pd.concat(lab_rows)
    lab[lab["is_phantom"] == 1].to_csv(out / "labels.csv", index=False)

    ev = cal.loc[cal["event_name_1"].notna(), ["date"]]
    promo = ev.merge(pd.DataFrame({"sku_id": wide["item_id"].unique()}), how="cross")
    promo["promo"] = 1
    promo.to_csv(out / "promotions.csv", index=False)

    st = pd.DataFrame({"store_id": list(stores)})
    st["city_tier"] = 1
    st["size_sqft"] = 0
    st.to_csv(out / "stores.csv", index=False)
    sk = price.reset_index().groupby("item_id")["sell_price"].mean().rename("price")
    sk = sk.reset_index().rename(columns={"item_id": "sku_id"})
    sk[sk["sku_id"].isin(wide["item_id"])].to_csv(out / "skus.csv", index=False)
    return out
