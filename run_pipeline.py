"""Command-line entry point.

    python run_pipeline.py sample                      # make sample data in data/sample
    python run_pipeline.py run --data data/sample      # score, rank and evaluate
    python run_pipeline.py run --data data/raw         # same on the organiser's data
    python run_pipeline.py m5 --m5-dir data/m5         # real-data check on Walmart M5
"""

import argparse
import json

from phantom.config import Config
from phantom.pipeline import run


def main():
    ap = argparse.ArgumentParser(description="Phantom Stock-Out Detector (RT-01)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample", help="generate sample data")
    s.add_argument("--out", default="data/sample")
    s.add_argument("--stores", type=int, default=6)
    s.add_argument("--skus", type=int, default=150)
    s.add_argument("--days", type=int, default=365)

    r = sub.add_parser("run", help="score, rank and evaluate")
    r.add_argument("--data", default="data/raw")
    r.add_argument("--out", default="outputs")
    r.add_argument("--budget", type=int, default=20)
    r.add_argument("--min-prob", type=float, default=0.20)
    r.add_argument("--eval-start", default=None, help="YYYY-MM-DD; default = last 20%% of days")

    m = sub.add_parser("m5", help="convert Walmart M5 with injected phantom events, then run")
    m.add_argument("--m5-dir", required=True)
    m.add_argument("--data", default="data/m5_converted")
    m.add_argument("--out", default="outputs_m5")
    m.add_argument("--stores", default="CA_1,TX_1,WI_1")
    m.add_argument("--max-items", type=int, default=400)

    a = ap.parse_args()
    if a.cmd == "sample":
        from phantom.simulate import make_sample_data
        p = make_sample_data(a.out, a.stores, a.skus, a.days)
        print(f"Sample data written to {p}")
        return
    if a.cmd == "m5":
        from phantom.m5 import convert_m5
        convert_m5(a.m5_dir, a.data, stores=tuple(a.stores.split(",")), max_items=a.max_items)
        report = run(a.data, a.out)
    else:
        cfg = Config(daily_budget=a.budget, min_probability=a.min_prob)
        report = run(a.data, a.out, cfg, a.eval_start)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
