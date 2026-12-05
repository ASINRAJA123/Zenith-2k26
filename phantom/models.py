"""The two ML models.

1. Demand model  - predicts how many units should sell today if the shelf really has stock.
2. Phantom model - predicts the probability that today's stock record is wrong.

LightGBM is used when installed; otherwise scikit-learn's HistGradientBoosting (same
family of model) is used so the project runs anywhere.
"""

import numpy as np
import pandas as pd

from .config import DEFAULT, Config
from .features import DEMAND_FEATURES, PHANTOM_FEATURES

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:  # pragma: no cover - depends on environment
    HAS_LGB = False
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

BACKEND = "lightgbm" if HAS_LGB else "sklearn-hgb"


def _demand_model(seed: int):
    if HAS_LGB:
        return lgb.LGBMRegressor(objective="poisson", n_estimators=300, learning_rate=0.05,
                                 num_leaves=31, min_child_samples=50, random_state=seed,
                                 verbose=-1)
    return HistGradientBoostingRegressor(loss="poisson", max_iter=300, learning_rate=0.05,
                                         min_samples_leaf=50, random_state=seed)


def _phantom_model(seed: int):
    if HAS_LGB:
        return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                                  min_child_samples=30, class_weight="balanced",
                                  random_state=seed, verbose=-1)
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                          min_samples_leaf=30, class_weight="balanced",
                                          random_state=seed)


def fit_demand(df: pd.DataFrame, train_mask: pd.Series, cfg: Config = DEFAULT):
    """Train on days with stock on the record, excluding long silences (likely phantom)."""
    m = train_mask & (df["on_hand"] > 0) & (df["silent_days"] < 7)
    if "is_phantom" in df.columns:
        m &= df["is_phantom"] == 0
    m &= df["rate_7"].notna()
    model = _demand_model(cfg.random_state)
    model.fit(df.loc[m, DEMAND_FEATURES], df.loc[m, "units_sold"])
    return model


def predict_demand(model, df: pd.DataFrame) -> np.ndarray:
    return np.clip(model.predict(df[DEMAND_FEATURES].fillna(0)), 1e-3, None)


def candidate_mask(df: pd.DataFrame) -> pd.Series:
    """Only rows with positive stock and zero sales can be a phantom stock-out."""
    return df["silent"].astype(bool)


def fit_phantom(df: pd.DataFrame, train_mask: pd.Series, cfg: Config = DEFAULT):
    """Supervised if labels exist for the training period, else None (rule score is used)."""
    if "is_phantom" not in df.columns:
        return None
    m = train_mask & candidate_mask(df)
    y = df.loc[m, "is_phantom"]
    if y.nunique() < 2:
        return None
    model = _phantom_model(cfg.random_state)
    model.fit(df.loc[m, PHANTOM_FEATURES].fillna(0), y)
    return model


def rule_probability(df: pd.DataFrame, cfg: Config = DEFAULT) -> np.ndarray:
    """Label-free score: chance of seeing this silence if the shelf really had stock,
    turned into a probability, and discounted when the whole chain is silent (delisting)."""
    p = 1.0 - df["p_run_if_stocked"].to_numpy()
    p = p * (1.0 - 0.8 * (df["chain_silent_share"] >= cfg.delist_store_share).to_numpy())
    return np.where(candidate_mask(df), p, 0.0)


def predict_phantom(model, df: pd.DataFrame, cfg: Config = DEFAULT) -> np.ndarray:
    cand = candidate_mask(df).to_numpy()
    if model is None:
        return rule_probability(df, cfg)
    prob = np.zeros(len(df))
    prob[cand] = model.predict_proba(df.loc[cand, PHANTOM_FEATURES].fillna(0))[:, 1]
    return prob
