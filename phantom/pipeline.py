"""End-to-end run: load -> features -> demand model -> phantom model -> daily lists -> metrics."""

import json
from pathlib import Path

import pandas as pd

from . import models
from .config import DEFAULT, Config
from .data import load_panel
from .features import add_features, add_run_features
from .metrics import event_report, precision_at_k, row_recall
from .rank import daily_lists


def time_split(df: pd.DataFrame, cfg: Config) -> pd.Timestamp:
    dates = sorted(df["date"].unique())
    return pd.Timestamp(dates[int(len(dates) * (1 - cfg.eval_fraction))])


def score_panel(df: pd.DataFrame, cfg: Config = DEFAULT, eval_start=None):
    df = add_features(df, cfg)
    eval_start = pd.Timestamp(eval_start) if eval_start else time_split(df, cfg)
    train = df["date"] < eval_start

    demand = models.fit_demand(df, train, cfg)
    df["expected"] = models.predict_demand(demand, df)
    df = add_run_features(df)

    phantom = models.fit_phantom(df, train, cfg)
    df["phantom_prob"] = models.predict_phantom(phantom, df, cfg)
    df.attrs.update(eval_start=str(eval_start.date()), backend=models.BACKEND,
                    phantom_mode="supervised" if phantom is not None else "rule-based")
    return df


def run(data_dir: str | Path, out_dir: str | Path = "outputs", cfg: Config = DEFAULT,
        eval_start=None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    panel = load_panel(data_dir, cfg)
    scored = score_panel(panel, cfg, eval_start)
    eval_start = pd.Timestamp(scored.attrs["eval_start"])

    alerts = daily_lists(scored, cfg)
    alerts.to_csv(out / "alerts_all_days.csv", index=False)
    alerts_eval = alerts[alerts["date"] >= eval_start]

    keep = ["date", "store_id", "sku_id", "units_sold", "on_hand", "expected", "promo",
            "silent_days", "phantom_prob", "price"]
    if "is_phantom" in scored.columns:
        keep.append("is_phantom")
    scored[keep].to_csv(out / "scored_panel.csv.gz", index=False, compression="gzip")

    report = {
        "rows": int(len(scored)),
        "stores": int(scored["store_id"].nunique()),
        "skus": int(scored["sku_id"].nunique()),
        "eval_start": scored.attrs["eval_start"],
        "model_backend": scored.attrs["backend"],
        "phantom_model": scored.attrs["phantom_mode"],
        "daily_budget": cfg.daily_budget,
        "alerts_in_eval": int(len(alerts_eval)),
    }
    if "is_phantom" in scored.columns:
        ev = scored[scored["date"] >= eval_start]
        report["precision_at_20"] = round(precision_at_k(alerts_eval), 3)
        report["row_recall"] = round(row_recall(alerts_eval, ev), 3)
        report["phantom_row_share"] = round(float(scored["is_phantom"].mean()), 4)
        report.update(event_report(alerts_eval, ev, cfg))

        # Baseline for comparison: the common "N zero-sales days" rule, same 20-check budget.
        base = scored[(scored["silent_days"] >= 7) & (scored["date"] >= eval_start)].copy()
        base = base.sort_values(["store_id", "date", "silent_days"], ascending=[True, True, False])
        base = base.groupby(["store_id", "date"]).head(cfg.daily_budget)
        report["baseline_7_zero_days_precision_at_20"] = round(precision_at_k(base), 3)

    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    return report
