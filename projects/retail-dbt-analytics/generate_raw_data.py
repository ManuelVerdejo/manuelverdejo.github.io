"""Generate realistic dirty raw retail + subscription CSV datasets for analytics engineering."""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"

DEFAULT_FX_RATES = {
    "EUR": 1.0000,
    "USD": 0.9220,  # 1 USD -> EUR
    "GBP": 1.1680,  # 1 GBP -> EUR
}


def fetch_live_fx_rates(fallback: dict[str, float] | None = None) -> tuple[dict[str, float], str]:
    """Fetch EUR-base FX rates from Frankfurter API, converting to unit -> EUR multipliers."""
    base = dict(fallback or DEFAULT_FX_RATES)
    url = "https://api.frankfurter.app/latest?from=EUR&to=USD,GBP"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "retail-dbt-analytics/1.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rates = payload["rates"]
        eur_per_usd = round(1.0 / float(rates["USD"]), 4)
        eur_per_gbp = round(1.0 / float(rates["GBP"]), 4)
        return {"EUR": 1.0, "USD": eur_per_usd, "GBP": eur_per_gbp}, f"live ({payload.get('date', 'api')})"
    except (OSError, ValueError, KeyError, ZeroDivisionError):
        return base, "deterministic-fallback"


def generate_raw_datasets(
    raw_dir: Path = RAW_DIR,
    seed: int = 42,
    use_live_fx: bool = False,
) -> dict:
    """Create raw CSV tables with intentional real-world data quality defects."""
    rng = np.random.default_rng(seed)
    raw_dir.mkdir(parents=True, exist_ok=True)

    months = pd.date_range("2024-01-01", "2025-12-01", freq="MS")
    channels = ["Organic", "Paid Search", "LinkedIn", "Referral", "Partner"]
    channel_weights = [0.28, 0.24, 0.16, 0.20, 0.12]
    countries = ["ES", "PT", "FR", "DE", "UK", "US"]
    country_weights = [0.38, 0.12, 0.14, 0.12, 0.12, 0.12]
    plans = ["Starter", "Growth", "Scale"]
    plan_prices = {"Starter": 39.0, "Growth": 99.0, "Scale": 249.0}
    plan_cogs_ratio = {"Starter": 0.22, "Growth": 0.26, "Scale": 0.30}

    # 1. FX rates across 24 months (daily snapshot on the 1st of each month)
    fx_base, fx_source = fetch_live_fx_rates(DEFAULT_FX_RATES) if use_live_fx else (dict(DEFAULT_FX_RATES), "deterministic")
    fx_rows = []
    for m_idx, dt in enumerate(months):
        drift_usd = 1.0 + 0.015 * np.sin(m_idx / 3.5) + float(rng.normal(0, 0.004))
        drift_gbp = 1.0 + 0.012 * np.cos(m_idx / 4.0) + float(rng.normal(0, 0.004))
        fx_rows.append({"fx_month": dt.strftime("%Y-%m"), "currency": "EUR", "eur_per_unit": 1.0})
        fx_rows.append({"fx_month": dt.strftime("%Y-%m"), "currency": "USD", "eur_per_unit": round(fx_base["USD"] * drift_usd, 4)})
        fx_rows.append({"fx_month": dt.strftime("%Y-%m"), "currency": "GBP", "eur_per_unit": round(fx_base["GBP"] * drift_gbp, 4)})
    fx_df = pd.DataFrame(fx_rows)

    # 2. Raw customers (with whitespace/casing noise & missing countries)
    n_customers = 960
    cust_rows = []
    cust_meta = []
    signup_weights = np.linspace(0.65, 1.35, len(months))
    signup_weights /= signup_weights.sum()

    for cid in range(1, n_customers + 1):
        m_idx = int(rng.choice(len(months), p=signup_weights))
        signup_dt = months[m_idx] + pd.Timedelta(days=int(rng.integers(0, 26)))
        ch = str(rng.choice(channels, p=channel_weights))
        country = str(rng.choice(countries, p=country_weights))
        plan_probs = [0.48, 0.36, 0.16] if ch in ("Organic", "Paid Search") else [0.30, 0.44, 0.26]
        plan = str(rng.choice(plans, p=plan_probs))
        currency = "GBP" if country == "UK" else ("USD" if country == "US" else "EUR")

        # Inject messy raw formatting
        raw_email = f"Customer.{cid:04d}@RetailDemo.local"
        if cid % 9 == 0:
            raw_email = f"  {raw_email.upper()}  "
        raw_channel = f" {ch.lower()} " if cid % 11 == 0 else (ch.upper() if cid % 17 == 0 else ch)
        raw_country = "" if cid % 23 == 0 else country

        cust_rows.append({
            "customer_id": cid,
            "email": raw_email,
            "signup_date": signup_dt.strftime("%Y-%m-%d"),
            "acquisition_channel": raw_channel,
            "country": raw_country,
            "plan_tier": plan,
            "default_currency": currency,
        })
        cust_meta.append((cid, m_idx, ch, plan, currency, signup_dt))

    customers_df = pd.DataFrame(cust_rows)

    # 3. Raw subscriptions & orders (multi-currency, churn, duplicates, cancelled/negative rows)
    sub_rows = []
    order_rows = []
    order_id = 1000
    sub_id = 5000

    base_monthly_churn = {"Organic": 0.036, "Paid Search": 0.056, "LinkedIn": 0.030, "Referral": 0.025, "Partner": 0.033}

    for cid, start_idx, ch, plan, currency, signup_dt in cust_meta:
        active = True
        fx_rate_lookup = {(r["fx_month"], r["currency"]): r["eur_per_unit"] for r in fx_rows}

        for m_idx in range(start_idx, len(months)):
            if not active:
                break
            dt = months[m_idx]
            ym = dt.strftime("%Y-%m")
            sub_id += 1
            order_id += 1

            # Churn probability slightly lower on higher tiers
            tier_mult = 1.15 if plan == "Starter" else (0.85 if plan == "Growth" else 0.65)
            churn_p = base_monthly_churn[ch] * tier_mult
            # Customers stay active at least in signup month
            churned = bool(m_idx > start_idx and rng.random() < churn_p)

            sub_rows.append({
                "subscription_id": sub_id,
                "customer_id": cid,
                "billing_month": ym,
                "plan_tier": plan,
                "status": "churned" if churned else "active",
            })

            fx = fx_rate_lookup[(ym, currency)]
            base_eur = plan_prices[plan]
            # Occasional add-on upsell for active customers
            addon_eur = float(rng.choice([0.0, 0.0, 0.0, 29.0, 59.0], p=[0.62, 0.14, 0.08, 0.11, 0.05]))
            gross_eur = base_eur + addon_eur
            discount_pct = float(rng.choice([0.0, 0.05, 0.10, 0.15], p=[0.65, 0.15, 0.14, 0.06]))
            net_eur = round(gross_eur * (1.0 - discount_pct), 2)
            cogs_eur = round(gross_eur * plan_cogs_ratio[plan], 2)

            gross_local = round(gross_eur / fx, 2)
            net_local = round(net_eur / fx, 2)
            cogs_local = round(cogs_eur / fx, 2)

            order_dt = dt + pd.Timedelta(days=int(rng.integers(0, 25)))
            if order_dt < signup_dt:
                order_dt = signup_dt
            updated_ts = (order_dt + pd.Timedelta(hours=int(rng.integers(1, 36)))).strftime("%Y-%m-%d %H:%M:%S")

            order_rows.append({
                "order_id": order_id,
                "customer_id": cid,
                "order_date": order_dt.strftime("%Y-%m-%d"),
                "currency": currency,
                "gross_amount": gross_local,
                "net_amount": net_local,
                "cogs_amount": cogs_local,
                "discount_pct": discount_pct,
                "status": "completed",
                "updated_at": updated_ts,
            })

            # Inject duplicate snapshot (~4%) with older updated_at
            if order_id % 25 == 0:
                older_ts = (order_dt + pd.Timedelta(minutes=15)).strftime("%Y-%m-%d %H:%M:%S")
                order_rows.append({
                    "order_id": order_id,
                    "customer_id": cid,
                    "order_date": order_dt.strftime("%Y-%m-%d"),
                    "currency": currency,
                    "gross_amount": round(gross_local * 0.9, 2),
                    "net_amount": round(net_local * 0.9, 2),
                    "cogs_amount": cogs_local,
                    "discount_pct": discount_pct,
                    "status": "pending",
                    "updated_at": older_ts,
                })

            if churned:
                active = False

    # Inject 6 cancelled orders and 4 negative test-transaction records
    for k in range(6):
        order_id += 1
        order_rows.append({
            "order_id": order_id,
            "customer_id": int(rng.integers(1, n_customers + 1)),
            "order_date": "2025-06-15",
            "currency": "EUR",
            "gross_amount": 99.0,
            "net_amount": 99.0,
            "cogs_amount": 25.0,
            "discount_pct": 0.0,
            "status": "cancelled",
            "updated_at": "2025-06-16 09:00:00",
        })
    for k in range(4):
        order_id += 1
        order_rows.append({
            "order_id": order_id,
            "customer_id": int(rng.integers(1, n_customers + 1)),
            "order_date": "2025-09-10",
            "currency": "EUR",
            "gross_amount": -49.0,
            "net_amount": -49.0,
            "cogs_amount": 0.0,
            "discount_pct": 0.0,
            "status": "completed",
            "updated_at": "2025-09-10 12:00:00",
        })

    orders_df = pd.DataFrame(order_rows)
    subs_df = pd.DataFrame(sub_rows)

    # 4. Marketing spend per channel and month (realistic SaaS/retail CAC differences)
    cac_targets = {
        "Organic": 180.0,
        "Referral": 240.0,
        "Partner": 390.0,
        "LinkedIn": 520.0,
        "Paid Search": 610.0,
    }
    spend_rows = []
    channel_canon = {c.lower(): c for c in channels}
    cust_ym = customers_df.copy()
    cust_ym["signup_month"] = cust_ym["signup_date"].str.slice(0, 7)
    cust_ym["clean_channel"] = cust_ym["acquisition_channel"].str.strip().str.lower().map(channel_canon)
    acquired = cust_ym.groupby(["signup_month", "clean_channel"]).size().to_dict()

    for dt in months:
        ym = dt.strftime("%Y-%m")
        for ch in channels:
            n_acq = int(acquired.get((ym, ch), 0))
            noise = float(rng.uniform(0.88, 1.14))
            spend = round(max(400.0, n_acq * cac_targets[ch] * noise), 2)
            spend_rows.append({
                "spend_month": ym,
                "acquisition_channel": ch,
                "marketing_spend_eur": spend,
                "campaigns_active": int(rng.integers(2, 7)),
            })
    spend_df = pd.DataFrame(spend_rows)

    customers_df.to_csv(raw_dir / "raw_customers.csv", index=False)
    orders_df.to_csv(raw_dir / "raw_orders.csv", index=False)
    subs_df.to_csv(raw_dir / "raw_subscriptions.csv", index=False)
    fx_df.to_csv(raw_dir / "raw_fx_rates.csv", index=False)
    spend_df.to_csv(raw_dir / "raw_marketing_spend.csv", index=False)

    return {
        "fx_source": fx_source,
        "raw_customers": len(customers_df),
        "raw_orders": len(orders_df),
        "raw_subscriptions": len(subs_df),
        "raw_fx_rates": len(fx_df),
        "raw_marketing_spend": len(spend_df),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate dirty raw retail analytics CSVs.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--live-fx", action="store_true", help="Try fetching live FX rates from Frankfurter API.")
    args = parser.parse_args()
    summary = generate_raw_datasets(seed=args.seed, use_live_fx=args.live_fx)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
