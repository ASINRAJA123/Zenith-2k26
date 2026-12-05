# Input data format

Put the organiser's files in `data/raw/` (this folder is git-ignored). One row per store, SKU and day.

| File | Required | Columns |
|---|---|---|
| `sales.csv` | yes | `date, store_id, sku_id, units_sold` |
| `inventory.csv` | yes | `date, store_id, sku_id, on_hand` (system-recorded stock) |
| `promotions.csv` | no | `date, sku_id, store_id` (blank = all stores), `promo` (1) |
| `stores.csv` | no | `store_id, size_sqft, format, city_tier` |
| `skus.csv` | no | `sku_id, category, price` |
| `labels.csv` | no | `date, store_id, sku_id, is_phantom`: used only for training and evaluation |

If the organiser's column names differ, set `Config.column_map` in `phantom/config.py`.

`python run_pipeline.py sample` writes a sample dataset in this format to `data/sample/`.
