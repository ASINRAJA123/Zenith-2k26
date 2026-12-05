"""Turn probabilities into each store's daily "go check this shelf" list."""

import pandas as pd

from .config import DEFAULT, Config


def signal_type(row, cfg: Config = DEFAULT) -> str:
    if row["chain_silent_share"] >= cfg.delist_store_share:
        return "possible delisting"
    return "phantom stock-out"


def reason(row) -> str:
    n = int(row["silent_days"])
    text = (f"No sales for {n} day{'s' if n != 1 else ''} vs ~{row['pre_rate']:.1f}/day "
            f"expected; system shows {int(row['on_hand'])} units")
    if row.get("promo_in_run", 0):
        text += " (even during a promotion)"
    return text + "."


def daily_lists(df: pd.DataFrame, cfg: Config = DEFAULT) -> pd.DataFrame:
    """Top `daily_budget` SKUs per store per day, ranked by probability x rupees at risk."""
    # Skip the warm-up weeks: a SKU needs a sales history before silence means anything.
    has_history = df[f"rate_{cfg.long_window}"].notna() & (df["pre_rate"] > 0)
    c = df[(df["phantom_prob"] >= cfg.min_probability) & has_history].copy()
    c["priority"] = c["phantom_prob"] * c["value_at_risk"].clip(lower=1)
    c = c.sort_values(["store_id", "date", "priority"], ascending=[True, True, False])
    c["rank"] = c.groupby(["store_id", "date"]).cumcount() + 1
    c = c[c["rank"] <= cfg.daily_budget].copy()
    c["confidence"] = c["phantom_prob"].round(3)
    c["signal"] = c.apply(signal_type, axis=1, cfg=cfg)
    c["reason"] = c.apply(reason, axis=1)
    cols = ["date", "store_id", "rank", "sku_id", "confidence", "value_at_risk",
            "on_hand", "silent_days", "signal", "reason"]
    if "is_phantom" in c.columns:
        cols.append("is_phantom")
    return c[cols].reset_index(drop=True)
