"""Load the raw CSV files into one daily panel: one row per store, SKU and day.

Expected files in the data folder (column names can be remapped in Config.column_map):

    sales.csv        date, store_id, sku_id, units_sold
    inventory.csv    date, store_id, sku_id, on_hand
    promotions.csv   date, sku_id, store_id (optional, blank = all stores), promo
    stores.csv       store_id, size_sqft, format, city_tier
    skus.csv         sku_id, category, price
    labels.csv       date, store_id, sku_id, is_phantom   (optional; only for training/evaluation)
"""

from pathlib import Path

import pandas as pd

from .config import DEFAULT, Config

KEYS = ["store_id", "sku_id", "date"]


def _read(path: Path, cfg: Config, required: bool = True) -> pd.DataFrame | None:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Missing required file: {path}")
        return None
    df = pd.read_csv(path)
    df = df.rename(columns=cfg.column_map)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    for col in ("store_id", "sku_id"):
        if col in df.columns:
            df[col] = df[col].astype(str)
    return df


def load_panel(data_dir: str | Path, cfg: Config = DEFAULT) -> pd.DataFrame:
    """Return the merged daily panel, sorted by store, SKU and date."""
    d = Path(data_dir)
    sales = _read(d / "sales.csv", cfg)
    inv = _read(d / "inventory.csv", cfg)
    promos = _read(d / "promotions.csv", cfg, required=False)
    stores = _read(d / "stores.csv", cfg, required=False)
    skus = _read(d / "skus.csv", cfg, required=False)
    labels = _read(d / "labels.csv", cfg, required=False)

    df = inv.merge(sales, on=KEYS, how="left")
    df["units_sold"] = df["units_sold"].fillna(0)

    df["promo"] = 0
    if promos is not None and len(promos):
        promos = promos.copy()
        promos["promo"] = promos.get("promo", 1)
        if "store_id" in promos.columns:
            chain = promos[promos["store_id"].isin(["", "nan", "None"]) | promos["store_id"].isna()]
            local = promos.drop(chain.index)
        else:
            chain, local = promos, promos.iloc[0:0]
        if len(local):
            df = df.drop(columns="promo").merge(
                local[KEYS + ["promo"]].drop_duplicates(KEYS), on=KEYS, how="left")
            df["promo"] = df["promo"].fillna(0)
        if len(chain):
            c = chain[["sku_id", "date", "promo"]].drop_duplicates(["sku_id", "date"])
            c = c.rename(columns={"promo": "promo_chain"})
            df = df.merge(c, on=["sku_id", "date"], how="left")
            df["promo"] = df[["promo", "promo_chain"]].max(axis=1).fillna(0)
            df = df.drop(columns="promo_chain")
    df["promo"] = df["promo"].astype(int)

    if stores is not None:
        df = df.merge(stores, on="store_id", how="left")
    if skus is not None:
        df = df.merge(skus, on="sku_id", how="left")
    if "price" not in df.columns:
        df["price"] = 1.0
    df["price"] = df["price"].fillna(df["price"].median())

    if labels is not None:
        df = df.merge(labels[KEYS + ["is_phantom"]], on=KEYS, how="left")
        df["is_phantom"] = df["is_phantom"].fillna(0).astype(int)

    return df.sort_values(KEYS).reset_index(drop=True)
