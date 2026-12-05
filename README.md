# Phantom Stock-Out Detector

**Zenith'2k26 · Track: Retail · Problem RT-01 · Team FLYERS (Bannari Amman Institute of Technology)**

Every morning, give each store manager a ranked list of the **20 shelves most likely to be empty while the system still shows stock**, with a plain-English reason for each one.

![Pipeline and an example alert](docs/architecture.png)

---

## The problem

A store's system says **6 units** of a product are in stock, but the shelf is empty because the units were lost, stolen or misplaced. The record never drops, so the product is **never reordered**, it still shows as **available online**, and sales sit at **zero for weeks** before anyone notices.

- In a study of about 370,000 records across 37 stores, **65% of inventory records were inaccurate** (DeHoratius & Raman, *Management Science*, 2008).
- Out-of-stocks and overstocks together cost retailers about **6.5% of global retail sales** (IHL Group, 2025).
- It is hard to detect because **zero-sales days are normal**: about 60% of daily item sales in Walmart's M5 data are zero. A simple "N days with no sales" rule floods managers with slow movers.
- A manager can physically check **only 20 SKUs per store per day**.

## Our approach

| Part | Fixes | How |
|---|---|---|
| **ML Demand Model** | Zero sales look normal | A gradient-boosting model (LightGBM, Poisson objective) predicts how many units *should* sell today. It uses the SKU's selling rate from **before** the silence began, plus weekday, month, promotion, price and store features. |
| **Silence Detector** | Stock record ≠ shelf | Finds runs of days with stock on the record but zero sales, how long the record has been frozen, and whether the run overlaps a promotion. |
| **Poisson evidence** | Zero sales look normal | Adds up expected demand across the silent run: P(this many zero days \| shelf really stocked) = e^(−Σ expected). Three quiet days mean little for a slow mover but are strong evidence for a fast mover. |
| **ML Phantom Scorer** | Stock record ≠ shelf | A gradient-boosting classifier turns the evidence into a probability that the record is wrong. With no labels it falls back to the Poisson rule score. |
| **Delisting filter** | No prioritisation | If a SKU goes silent in ≥60% of stores at once, it is tagged as a *possible delisting* and scored down, because it is not a store-level problem. |
| **Top-20 Ranker** | No prioritisation | Ranks by **probability × rupees at risk** (stock on record × price) and keeps the top 20 per store per day. |
| **Manager dashboard** | Trust | A Streamlit page with the daily list and a 60-day chart of sales, expected demand and system stock for any flagged SKU. |

**What is different:** the common approach flags "N straight zero-sales days". We compare sales with *expected* demand, so slow movers are not flagged and fast movers are caught within a day or two. We also rank within the real 20-check budget instead of producing an unbounded alert list.

## Results on the sample data

Evaluated on the last 20% of days, which no model saw during training. This uses the bundled sample generator (6 stores × 150 SKUs × 365 days, about 2.9% phantom rows), **not** the organiser's data.

| Metric | Ours | Baseline: "7 zero-sales days", same 20-check budget |
|---|---|---|
| Precision@20 per store-day | **0.33** | 0.21 |
| Recall on phantom rows | 0.85 | – |
| Phantom events caught | 84% (80 of 95) | – |
| Median days from start of event to first alert | 1 | – |
| Estimated margin recovered | ~₹22 lakh / year (6 stores) | – |

*Why precision isn't closer to 1:* with about 4 true phantom rows per store per day, a full list of 20 can be at most about 20% correct. We beat that because the list is shorter on days when the model isn't confident. Rerun `python run_pipeline.py run` on the organiser's data to get the real numbers. `outputs/metrics.json` also prints the rupee arithmetic step by step.

## Quick start

```bash
git clone <your-repo-url>
cd phantom-stockout-detector
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_pipeline.py sample                 # 1. make sample data in data/sample
python run_pipeline.py run --data data/sample # 2. train, score, rank, evaluate -> outputs/
streamlit run app.py                          # 3. open the manager dashboard
pytest -q                                     # tests
```

### On the organiser's data

Put the files in `data/raw/` (see [`data/README.md`](data/README.md) for the expected columns) and run:

```bash
python run_pipeline.py run --data data/raw --budget 20
```

If their column names differ, map them in `phantom/config.py` → `Config.column_map`, for example `{"qty": "units_sold"}`.

### Real-data check: Walmart M5

M5 has real daily sales but no stock column, so we run our inventory simulator on the **real sales** and inject known phantom events. This tests whether the detector finds them amid real demand noise.

```bash
# download sales_train_evaluation.csv, calendar.csv, sell_prices.csv from
# https://www.kaggle.com/c/m5-forecasting-accuracy/data into data/m5/
python run_pipeline.py m5 --m5-dir data/m5 --stores CA_1,TX_1,WI_1 --max-items 400
```

## Outputs

| File | What it contains |
|---|---|
| `outputs/alerts_all_days.csv` | Daily lists: date, store, rank, SKU, confidence, ₹ at risk, signal type, reason |
| `outputs/scored_panel.csv.gz` | Every store-SKU-day with expected demand and phantom probability (used by the dashboard) |
| `outputs/metrics.json` | Precision@20, recall, event recall, baseline comparison, ₹ recovered with arithmetic |

A real alert from the sample run (held-out period). It was confirmed as a phantom by the label:

```
2025-10-20, S01, rank 2, SKU0103, confidence 0.999, ₹4,752 at risk, phantom stock-out,
"No sales for 2 days vs ~5.5/day expected; system shows 48 units (even during a promotion)."
```

For a slow mover (~0.2/day), two silent days give P ≈ e^(−0.4) ≈ 0.67: normal, so no alert.
For SKU0103 (~5.5/day, on promotion), two silent days give P ≈ e^(−11) ≈ 0.00002, so it goes to the top of the list.

## Project structure

```
phantom-stockout-detector/
├── app.py                  # Streamlit manager dashboard
├── run_pipeline.py         # CLI: sample | run | m5
├── phantom/
│   ├── config.py           # budget, thresholds, margin, column mapping
│   ├── data.py             # load and merge the CSVs into a daily panel
│   ├── features.py         # silence runs, pre-silence rate, frozen record, chain-wide silence
│   ├── models.py           # ML demand model and ML phantom classifier
│   ├── rank.py             # top-20 per store-day with reasons
│   ├── metrics.py          # precision@20, recall, event recall, ₹ recovered
│   ├── pipeline.py         # end-to-end run with time-based split
│   ├── simulate.py         # inventory simulator with phantom-event injection
│   └── m5.py               # Walmart M5 converter (real sales + injected events)
├── tests/test_pipeline.py
├── data/README.md          # input format
└── docs/architecture.png
```

## Design decisions

| Decision | Rejected alternative | Why |
|---|---|---|
| Rank by probability × ₹ at risk | Rank by number of zero days | With only 20 checks, expensive SKUs matter more |
| Evidence = expected demand over the silence | One fixed N for every SKU | A fixed N floods the list with slow movers |
| Time-based train/evaluation split | Random split | A random split leaks future days into training |
| Rate measured *before* the silence | Plain rolling mean | A rolling mean drifts towards zero during the silence and hides it |
| LightGBM, with scikit-learn fallback | Prophet per SKU | Thousands of series; one global model is faster and uses cross-SKU patterns |

## Limitations and honesty

- **Data:** the bundled `sample` data is generated by `phantom/simulate.py` so the code runs before the organiser's data arrives. The organiser's dataset is also synthetic. M5 provides real sales, but the phantom events in it are injected.
- **Few labels:** only about 3% of rows are phantom, so the classifier can overfit. We use class weights, a time-based split, and a label-free Poisson rule as a fallback.
- **No cameras or RFID** (as the problem states). Detection relies only on sales and stock signals.
- **Rupee estimate** assumes a 30% gross margin and that a flagged shelf is fixed on the day it is flagged. Change `gross_margin` in `config.py` as needed.

## Roadmap (stretch goal)

Distinguish **phantom** (stock gone) from **misplaced** (stock in the wrong place; sales resume after the check) and **delisted** (silent chain-wide). The delisting signal is already implemented. Misplacement needs feedback from manager checks.

## Team

**FLYERS**, Bannari Amman Institute of Technology. *Add member names here.*

## Sources

- DeHoratius, N. & Raman, A. (2008). Inventory Record Inaccuracy: An Empirical Analysis. *Management Science* 54(4).
- IHL Group, inventory distortion research (2025).
- Makridakis et al., M5 Forecasting Competition dataset (Walmart), Kaggle.

## License

MIT, see [LICENSE](LICENSE).
