"""Feature engineering. Every feature uses only information available up to that morning."""

import numpy as np
import pandas as pd

from .config import DEFAULT, Config


def _run_length(flag: pd.Series, sid: pd.Series) -> pd.Series:
    """Consecutive days (within each series) on which `flag` is True; 0 when False."""
    breaks = (~flag).astype(int).groupby(sid).cumsum()
    return flag.astype(int).groupby([sid, breaks]).cumsum().where(flag, 0)


def add_features(df: pd.DataFrame, cfg: Config = DEFAULT) -> pd.DataFrame:
    df = df.sort_values(["store_id", "sku_id", "date"]).reset_index(drop=True)
    sid = df.groupby(["store_id", "sku_id"], sort=False).ngroup()
    df["sid"] = sid

    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month

    # Normal selling rate, from previous days only.
    lag = df.groupby(sid)["units_sold"].shift(1)
    for w in (cfg.short_window, cfg.long_window):
        df[f"rate_{w}"] = (lag.groupby(sid).rolling(w, min_periods=max(3, w // 4)).mean()
                           .reset_index(level=0, drop=True))
    df["zero_share_90"] = ((lag == 0).astype(float).where(lag.notna())
                           .groupby(sid).rolling(90, min_periods=14).mean()
                           .reset_index(level=0, drop=True))

    # Silence: stock says positive but nothing sold.
    silent = (df["on_hand"] > 0) & (df["units_sold"] == 0)
    df["silent"] = silent.astype(int)
    df["silent_days"] = _run_length(silent, sid)

    # The rate *before* the silence started, so the baseline is not dragged down by it.
    rl = f"rate_{cfg.long_window}"
    start = silent & (df["silent_days"] == 1)
    df["pre_rate"] = (df[rl].where(~silent | start)).groupby(sid).ffill()
    df["pre_rate"] = df["pre_rate"].fillna(df[rl]).fillna(0.0)
    rs = f"rate_{cfg.short_window}"
    df["pre_rate_short"] = (df[rs].where(~silent | start)).groupby(sid).ffill()
    df["pre_rate_short"] = df["pre_rate_short"].fillna(df[rs]).fillna(0.0)

    # How long the system record has not moved.
    same = df.groupby(sid)["on_hand"].diff().eq(0)
    df["frozen_days"] = _run_length(same, sid)

    # Chain-wide silence: if a SKU is silent in most stores at once, it is likely
    # delisted or out of season, not a store-level phantom.
    long_silent = (df["silent_days"] >= 7).astype(float)
    df["chain_silent_share"] = long_silent.groupby([df["sku_id"], df["date"]]).transform("mean")

    df["value_at_risk"] = df["on_hand"].clip(lower=0) * df["price"]
    for col in ("city_tier", "size_sqft"):
        if col not in df.columns:
            df[col] = 0
    return df


DEMAND_FEATURES = ["pre_rate", "pre_rate_short", "zero_share_90", "dow", "month",
                   "promo", "price", "city_tier", "size_sqft"]

PHANTOM_FEATURES = ["silent_days", "expected_in_run", "neg_log_p_run", "pre_rate",
                    "zero_share_90", "frozen_days", "on_hand", "promo_in_run",
                    "chain_silent_share", "price", "dow"]


def add_run_features(df: pd.DataFrame) -> pd.DataFrame:
    """Needs `expected` (from the demand model). Adds the Poisson evidence for the silence."""
    silent = df["silent"].astype(bool)
    breaks = (~silent).astype(int).groupby(df["sid"]).cumsum()
    grp = [df["sid"], breaks]
    exp_today = df["expected"].where(silent, 0.0)
    df["expected_in_run"] = exp_today.groupby(grp).cumsum()
    # P(zero sales for the whole run | shelf really has stock) = exp(-sum of expected demand).
    df["neg_log_p_run"] = df["expected_in_run"]
    df["p_run_if_stocked"] = np.exp(-df["expected_in_run"])
    df["promo_in_run"] = df["promo"].where(silent, 0).groupby(grp).cummax()
    return df
