"""Central settings. Change values here instead of editing the pipeline code."""

from dataclasses import dataclass, field


@dataclass
class Config:
    # Daily verification budget: a manager can physically check this many SKUs per store per day.
    daily_budget: int = 20

    # Minimum phantom probability for a SKU to be allowed on the list at all.
    min_probability: float = 0.20

    # Rolling windows (days) used to estimate a SKU's normal selling rate.
    short_window: int = 7
    long_window: int = 28

    # Share of the timeline (from the end) held out for evaluation. Models never see these days.
    eval_fraction: float = 0.20

    # If a SKU is silent in at least this share of stores at once, it is more likely
    # delisted or discontinued than a store-level phantom stock-out.
    delist_store_share: float = 0.60

    # Gross margin used for the "rupees recovered" estimate.
    gross_margin: float = 0.30

    random_state: int = 42

    # Map the organiser's column names to ours if they differ, e.g. {"qty": "units_sold"}.
    column_map: dict = field(default_factory=dict)


DEFAULT = Config()
