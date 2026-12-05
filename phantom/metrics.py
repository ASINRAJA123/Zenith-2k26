"""Our own scoring, mirroring the organiser's evaluate.py: precision@20 per store-day and
recall on labelled phantom rows. Also an estimate of annual rupees recovered."""

import numpy as np
import pandas as pd

from .config import DEFAULT, Config


def precision_at_k(alerts: pd.DataFrame) -> float:
    """Mean share of correct alerts per store-day list (store-days with no list are skipped)."""
    if alerts.empty:
        return 0.0
    return float(alerts.groupby(["store_id", "date"])["is_phantom"].mean().mean())


def row_recall(alerts: pd.DataFrame, panel_eval: pd.DataFrame) -> float:
    total = int(panel_eval["is_phantom"].sum())
    return float(alerts["is_phantom"].sum()) / total if total else 0.0


def _events(panel: pd.DataFrame) -> pd.DataFrame:
    """Group consecutive phantom days of one store-SKU into events."""
    p = panel[["store_id", "sku_id", "date", "is_phantom", "pre_rate", "price"]].copy()
    p = p.sort_values(["store_id", "sku_id", "date"])
    p["ev"] = (p["is_phantom"].diff().fillna(p["is_phantom"]) == 1).astype(int)
    p["ev"] = p.groupby(["store_id", "sku_id"])["ev"].cumsum()
    p = p[p["is_phantom"] == 1]
    return p.groupby(["store_id", "sku_id", "ev"]).agg(
        start=("date", "min"), end=("date", "max"), rate=("pre_rate", "first"),
        price=("price", "first")).reset_index()


def event_report(alerts: pd.DataFrame, panel_eval: pd.DataFrame,
                 cfg: Config = DEFAULT) -> dict:
    """Event recall, days saved and annual rupees recovered (arithmetic shown)."""
    ev = _events(panel_eval)
    if ev.empty:
        return {"events": 0}
    hits = alerts[alerts["is_phantom"] == 1][["store_id", "sku_id", "date"]]
    first = hits.groupby(["store_id", "sku_id"])["date"].apply(list).to_dict()
    saved_days, caught, detect_lag = [], 0, []
    for r in ev.itertuples():
        ds = [d for d in first.get((r.store_id, r.sku_id), []) if r.start <= d <= r.end]
        if ds:
            caught += 1
            detect_lag.append((min(ds) - r.start).days)
            saved_days.append(((r.end - min(ds)).days, r.rate, r.price))
    lost_sales = sum(d * rate * price for d, rate, price in saved_days)
    n_days = panel_eval["date"].nunique()
    n_stores = panel_eval["store_id"].nunique()
    annual = lost_sales * cfg.gross_margin * 365 / max(n_days, 1)
    return {
        "events": int(len(ev)),
        "events_caught": int(caught),
        "event_recall": round(caught / len(ev), 3),
        "median_days_to_detect": float(np.median(detect_lag)) if detect_lag else None,
        "sales_rupees_restored_in_eval": round(lost_sales),
        "gross_margin": cfg.gross_margin,
        "eval_days": int(n_days),
        "stores": int(n_stores),
        "annual_margin_recovered_rupees": round(annual),
        "arithmetic": (f"sum(days saved x rate x price) = Rs {lost_sales:,.0f} over {n_days} days; "
                       f"x margin {cfg.gross_margin} x 365/{n_days} = Rs {annual:,.0f} per year "
                       f"for {n_stores} stores"),
    }
