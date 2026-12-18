"""Generate relational e-commerce CSV datasets with realistic data quality anomalies."""

from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"


def generate_datasets(data_dir: Path | None = None, seed: int = 42) -> dict[str, Path]:
    rng = np.random.default_rng(seed)
    target_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    # 1. Customers (600 rows, ~4% missing region)
    regions = ["Madrid", "Cataluña", "Andalucía", "Valencia", "País Vasco", "Galicia"]
    segments = ["Consumer", "SMB", "Enterprise"]
    cust_rows = []
    signup_map = {}
    base_signup = datetime(2023, 6, 1)
    for cid in range(1, 601):
        signup = base_signup + timedelta(days=int(rng.integers(0, 540)))
        signup_map[cid] = signup
        reg = None if rng.random() < 0.04 else str(rng.choice(regions, p=[0.28, 0.24, 0.18, 0.14, 0.09, 0.07]))
        seg = str(rng.choice(segments, p=[0.62, 0.26, 0.12]))
        cust_rows.append({
            "customer_id": cid,
            "customer_name": f"Customer_{cid:04d}",
            "segment": seg,
            "region": reg if reg is not None else "",
            "signup_date": signup.strftime("%Y-%m-%d"),
        })
    customers_df = pd.DataFrame(cust_rows)

    # 2. Products (40 rows across 5 categories)
    categories = {
        "Electronics": (85.0, 620.0),
        "Office & Ergonomics": (35.0, 290.0),
        "Home & Smart": (25.0, 210.0),
        "Accessories": (12.0, 65.0),
        "Software & Licenses": (45.0, 320.0),
    }
    prod_rows = []
    cat_keys = list(categories.keys())
    for pid in range(1, 41):
        cat = cat_keys[(pid - 1) % len(cat_keys)]
        low, high = categories[cat]
        price = round(float(rng.uniform(low, high)), 2)
        margin = round(float(rng.uniform(0.28, 0.58)), 2)
        prod_rows.append({
            "product_id": pid,
            "product_name": f"{cat.split()[0]}_SKU_{pid:03d}",
            "category": cat,
            "unit_price": price,
            "unit_cost": round(price * (1.0 - margin), 2),
        })
    products_df = pd.DataFrame(prod_rows)

    # 3. Orders (3,200 unique orders across 2024-01-01 to 2025-12-31 + ~45 duplicates)
    start_dt = datetime(2024, 1, 1)
    end_dt = datetime(2025, 12, 31)
    # Give core customers higher repeat propensity for realistic RFM & cohorts
    cust_weights = rng.pareto(1.8, size=600) + 0.3
    cust_weights /= cust_weights.sum()

    order_rows = []
    valid_order_ids = []
    for oid in range(1, 3201):
        cid = int(rng.choice(np.arange(1, 601), p=cust_weights))
        min_order_dt = max(start_dt, signup_map[cid])
        span_days = max(1, (end_dt - min_order_dt).days)
        # Slight upward seasonal trend within valid post-signup window
        day_offset = int(np.clip(rng.beta(1.25, 1.0) * span_days, 0, span_days))
        odate = min_order_dt + timedelta(days=day_offset)
        status = str(rng.choice(["completed", "cancelled", "refunded"], p=[0.91, 0.06, 0.03]))
        updated = odate + timedelta(hours=int(rng.integers(1, 48)))
        row = {
            "order_id": oid,
            "customer_id": cid,
            "order_date": odate.strftime("%Y-%m-%d"),
            "status": status,
            "channel": str(rng.choice(["Web", "Mobile App", "B2B Direct"], p=[0.54, 0.30, 0.16])),
            "updated_at": updated.strftime("%Y-%m-%d %H:%M:%S"),
        }
        order_rows.append(row)
        valid_order_ids.append(oid)

    # Inject 45 duplicate order_id rows with older updated_at timestamps
    dup_indices = rng.choice(len(order_rows), size=45, replace=False)
    for idx in dup_indices:
        orig = dict(order_rows[idx])
        older_ts = datetime.strptime(orig["updated_at"], "%Y-%m-%d %H:%M:%S") - timedelta(hours=12)
        orig["updated_at"] = older_ts.strftime("%Y-%m-%d %H:%M:%S")
        orig["status"] = "pending"
        order_rows.append(orig)

    orders_df = pd.DataFrame(order_rows)

    # 4. Order Items (~6,500 lines + 12 negative-quantity test records)
    price_map = dict(zip(products_df["product_id"], products_df["unit_price"]))
    item_rows = []
    item_id = 1
    for oid in valid_order_ids:
        n_items = int(rng.choice([1, 2, 3, 4], p=[0.42, 0.33, 0.17, 0.08]))
        chosen_pids = rng.choice(np.arange(1, 41), size=n_items, replace=False)
        for pid in chosen_pids:
            qty = int(rng.choice([1, 2, 3, 5], p=[0.60, 0.24, 0.11, 0.05]))
            disc = float(rng.choice([0.0, 0.05, 0.10, 0.15], p=[0.62, 0.18, 0.13, 0.07]))
            item_rows.append({
                "order_item_id": item_id,
                "order_id": int(oid),
                "product_id": int(pid),
                "quantity": qty,
                "unit_price": round(price_map[int(pid)] * (1.0 - disc), 2),
                "discount_pct": disc,
            })
            item_id += 1

    # Inject 12 invalid negative-quantity test records to test SQL filtering
    for _ in range(12):
        oid = int(rng.choice(valid_order_ids))
        pid = int(rng.integers(1, 41))
        item_rows.append({
            "order_item_id": item_id,
            "order_id": oid,
            "product_id": pid,
            "quantity": -1,
            "unit_price": price_map[pid],
            "discount_pct": 0.0,
        })
        item_id += 1

    items_df = pd.DataFrame(item_rows)

    paths = {
        "customers": target_dir / "customers.csv",
        "products": target_dir / "products.csv",
        "orders": target_dir / "orders.csv",
        "order_items": target_dir / "order_items.csv",
    }
    customers_df.to_csv(paths["customers"], index=False)
    products_df.to_csv(paths["products"], index=False)
    orders_df.to_csv(paths["orders"], index=False)
    items_df.to_csv(paths["order_items"], index=False)
    return paths


if __name__ == "__main__":
    out = generate_datasets()
    for name, path in out.items():
        print(f"Generated {name}: {path}")
