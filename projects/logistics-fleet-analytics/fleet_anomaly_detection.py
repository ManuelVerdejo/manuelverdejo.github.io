"""Anonymized European Freight Fleet Analytics: Fuel Prediction (GBR) & Anomaly Detection (Isolation Forest)."""

import html
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
from sklearn.metrics import mean_absolute_error, precision_recall_fscore_support, r2_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
FIGURES_DIR = BASE_DIR / "figures"

CORRIDORS = [
    ("Huelva – Madrid", 610, 0.28, 38.0, 1.56),
    ("Madrid – Barcelona", 625, 0.42, 72.0, 1.58),
    ("Valencia – Lyon", 1040, 0.52, 118.0, 1.62),
    ("Sevilla – Lisboa", 455, 0.22, 24.0, 1.54),
    ("Bilbao – París", 910, 0.48, 105.0, 1.64),
]


def generate_fleet_dataset(n_trips: int = 1500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for idx in range(1, n_trips + 1):
        name, base_dist, base_grade, base_toll, diesel_price = CORRIDORS[idx % len(CORRIDORS)]
        distance_km = round(float(base_dist * rng.uniform(0.92, 1.08)), 1)
        payload_tons = round(float(rng.uniform(8.0, 24.5)), 2)
        elevation_gain_m = round(float(distance_km * base_grade * rng.uniform(0.75, 1.35) * 4.5), 1)
        avg_speed_kmh = round(float(rng.uniform(72.0, 88.0)), 1)

        # Physics-inspired baseline fuel consumption (L)
        l_per_100 = 24.5 + 0.42 * payload_tons + 0.0028 * elevation_gain_m + 0.08 * max(0.0, avg_speed_kmh - 80.0)
        expected_fuel_l = round(distance_km * (l_per_100 / 100.0), 2)

        is_anomaly = int(rng.random() < 0.05)
        if is_anomaly:
            # Excessive fuel burn / siphoning / mechanical drag (+24% to +48%)
            actual_fuel_l = round(expected_fuel_l * float(rng.uniform(1.24, 1.48)), 2)
        else:
            actual_fuel_l = round(expected_fuel_l * float(rng.normal(1.0, 0.028)), 2)

        fuel_cost_eur = round(actual_fuel_l * diesel_price, 2)
        toll_eur = round(base_toll * float(rng.uniform(0.95, 1.12)), 2)
        drive_hours = distance_km / avg_speed_kmh
        driver_cost_eur = round(drive_hours * 31.5, 2)
        insurance_eur = round(distance_km * 0.14 + payload_tons * 1.1, 2)
        base_cost = fuel_cost_eur + toll_eur + driver_cost_eur + insurance_eur

        # Corridor-specific pricing power
        target_margin = {"Huelva – Madrid": 0.19, "Madrid – Barcelona": 0.17, "Valencia – Lyon": 0.21, "Sevilla – Lisboa": 0.15, "Bilbao – París": 0.22}[name]
        revenue_eur = round((expected_fuel_l * diesel_price + toll_eur + driver_cost_eur + insurance_eur) * (1.0 + target_margin) * float(rng.uniform(0.97, 1.05)), 2)

        rows.append({
            "trip_id": f"TR-{idx:04d}",
            "route_corridor": name,
            "distance_km": distance_km,
            "payload_tons": payload_tons,
            "elevation_gain_m": elevation_gain_m,
            "avg_speed_kmh": avg_speed_kmh,
            "expected_fuel_l": expected_fuel_l,
            "actual_fuel_l": actual_fuel_l,
            "fuel_cost_eur": fuel_cost_eur,
            "toll_eur": toll_eur,
            "driver_cost_eur": driver_cost_eur,
            "insurance_eur": insurance_eur,
            "revenue_eur": revenue_eur,
            "is_true_anomaly": is_anomaly,
        })

    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "fleet_trips.csv", index=False)
    return df


def _render_fuel_anomalies_svg(df: pd.DataFrame, out_path: Path) -> None:
    w, h = 820, 340
    pad_l, pad_r, pad_t, pad_b = 70, 30, 44, 50
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    max_x = max(df["distance_km"].max(), 1.0) * 1.05
    min_x = df["distance_km"].min() * 0.92
    max_y = max(df["actual_fuel_l"].max(), 1.0) * 1.06

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="Fuel Consumption Anomalies">',
        '<rect width="100%" height="100%" rx="12" fill="#171c26"/>',
        '<text x="70" y="26" fill="#f8fafc" font-family="Inter,Segoe UI,sans-serif" font-size="14" font-weight="700">Detección de Anomalías de Consumo (Isolation Forest + GBR)</text>',
    ]
    for i in range(5):
        y = pad_t + plot_h * (1 - i / 4)
        val = max_y * i / 4
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#262e3d" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#8b98ad" font-family="monospace" font-size="10">{val:.0f} L</text>')

    # Sample up to 360 normal points + all flagged anomalies for crisp SVG rendering
    normal_sample = df[df["predicted_anomaly"] == 0].iloc[::4]
    anoms = df[df["predicted_anomaly"] == 1]

    for _, row in normal_sample.iterrows():
        cx = pad_l + ((row["distance_km"] - min_x) / (max_x - min_x)) * plot_w
        cy = pad_t + plot_h - (row["actual_fuel_l"] / max_y) * plot_h
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.6" fill="#38bdf8" fill-opacity="0.48"/>')

    for _, row in anoms.iterrows():
        cx = pad_l + ((row["distance_km"] - min_x) / (max_x - min_x)) * plot_w
        cy = pad_t + plot_h - (row["actual_fuel_l"] / max_y) * plot_h
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.4" fill="#ef4444" fill-opacity="0.88" stroke="#0f131a" stroke-width="1">'
            f'<title>{html.escape(row["trip_id"])}: {row["actual_fuel_l"]:.1f}L vs pred {row["pred_fuel_l"]:.1f}L</title></circle>'
        )

    parts.append(f'<text x="{pad_l + plot_w/2:.1f}" y="{h - 14}" text-anchor="middle" fill="#8b98ad" font-family="Inter,sans-serif" font-size="11">Distancia del Trayecto (km)</text>')
    parts.append('<circle cx="545" cy="21" r="4" fill="#38bdf8"/><text x="555" y="25" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="11">Viaje Normal</text>')
    parts.append('<circle cx="655" cy="21" r="4.5" fill="#ef4444"/><text x="665" y="25" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="11">Anomalía Detectada</text>')
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def _render_corridor_margin_svg(corridor_stats: list[dict], out_path: Path) -> None:
    w, h = 820, 300
    pad_l, pad_r, pad_t, pad_b = 175, 95, 44, 30
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    max_m = max((c["net_margin_pct"] for c in corridor_stats), default=1.0) * 1.2

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="Route Corridor Profitability">',
        '<rect width="100%" height="100%" rx="12" fill="#171c26"/>',
        '<text x="28" y="26" fill="#f8fafc" font-family="Inter,Segoe UI,sans-serif" font-size="14" font-weight="700">Margen Neto (%) y Coste/km por Corredor Logístico</text>',
    ]
    slot = plot_h / max(len(corridor_stats), 1)
    bar_h = min(30.0, slot * 0.62)

    for idx, c in enumerate(corridor_stats):
        cy = pad_t + idx * slot + (slot - bar_h) / 2
        bw = (c["net_margin_pct"] / max_m) * plot_w
        parts.append(f'<text x="{pad_l - 12}" y="{cy + bar_h * 0.68:.1f}" text-anchor="end" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="12" font-weight="600">{html.escape(c["route_corridor"])}</text>')
        parts.append(f'<rect x="{pad_l}" y="{cy:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="5" fill="#10b981"/>')
        lbl = f'{c["net_margin_pct"]:.1f}% (€{c["cost_per_km"]:.2f}/km)'
        parts.append(f'<text x="{pad_l + bw + 8:.1f}" y="{cy + bar_h * 0.68:.1f}" fill="#f8fafc" font-family="monospace" font-size="11">{html.escape(lbl)}</text>')

    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def run_fleet_pipeline() -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = generate_fleet_dataset(n_trips=1500, seed=42)

    feature_cols = ["distance_km", "payload_tons", "elevation_gain_m", "avg_speed_kmh"]
    normal_df = df[df["is_true_anomaly"] == 0]
    X_train, X_test, y_train, y_test = train_test_split(
        normal_df[feature_cols], normal_df["actual_fuel_l"], test_size=0.25, random_state=42
    )

    gbr = GradientBoostingRegressor(n_estimators=140, max_depth=3, learning_rate=0.06, random_state=42)
    gbr.fit(X_train, y_train)
    test_preds = gbr.predict(X_test)
    r2 = float(r2_score(y_test, test_preds))
    mae = float(mean_absolute_error(y_test, test_preds))

    df["pred_fuel_l"] = gbr.predict(df[feature_cols])
    df["fuel_residual_l"] = df["actual_fuel_l"] - df["pred_fuel_l"]
    df["fuel_residual_pct"] = (df["fuel_residual_l"] / df["pred_fuel_l"]) * 100.0

    iso = IsolationForest(contamination=0.052, random_state=42)
    iso_feats = df[["fuel_residual_l", "fuel_residual_pct", "distance_km", "payload_tons"]]
    iso_labels = iso.fit_predict(iso_feats)
    # Require positive excessive fuel burn to avoid flagging unusually efficient trips
    df["predicted_anomaly"] = ((iso_labels == -1) & (df["fuel_residual_pct"] > 12.0)).astype(int)

    prec, rec, f1, _ = precision_recall_fscore_support(
        df["is_true_anomaly"], df["predicted_anomaly"], average="binary", zero_division=0
    )

    df["total_cost_eur"] = df["fuel_cost_eur"] + df["toll_eur"] + df["driver_cost_eur"] + df["insurance_eur"]
    df["net_margin_eur"] = df["revenue_eur"] - df["total_cost_eur"]

    flagged = df[df["predicted_anomaly"] == 1]
    excess_fuel_eur = float(np.maximum(0.0, flagged["fuel_residual_l"]).sum() * 1.58)
    annualized_savings_eur = round(excess_fuel_eur * 1.25, 2)

    corridor_grp = df.groupby("route_corridor", as_index=False).agg(
        trips=("trip_id", "count"),
        total_revenue=("revenue_eur", "sum"),
        total_cost=("total_cost_eur", "sum"),
        total_margin=("net_margin_eur", "sum"),
        total_km=("distance_km", "sum"),
        anomalies=("predicted_anomaly", "sum"),
    )
    corridor_stats = []
    for _, r in corridor_grp.iterrows():
        corridor_stats.append({
            "route_corridor": r["route_corridor"],
            "trips": int(r["trips"]),
            "net_margin_pct": round(float(r["total_margin"] / r["total_revenue"] * 100.0), 2),
            "cost_per_km": round(float(r["total_cost"] / r["total_km"]), 3),
            "anomalies_flagged": int(r["anomalies"]),
        })
    corridor_stats.sort(key=lambda x: x["net_margin_pct"], reverse=True)

    metrics = {
        "dataset_trips": int(len(df)),
        "true_anomalies": int(df["is_true_anomaly"].sum()),
        "flagged_anomalies": int(df["predicted_anomaly"].sum()),
        "fuel_model_r2": round(r2, 4),
        "fuel_model_mae_l": round(mae, 2),
        "anomaly_precision": round(float(prec), 4),
        "anomaly_recall": round(float(rec), 4),
        "anomaly_f1": round(float(f1), 4),
        "estimated_annual_savings_eur": annualized_savings_eur,
        "corridors": corridor_stats,
    }

    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _render_fuel_anomalies_svg(df, FIGURES_DIR / "fuel_anomalies.svg")
    _render_corridor_margin_svg(corridor_stats, FIGURES_DIR / "route_profitability.svg")
    return metrics


if __name__ == "__main__":
    res = run_fleet_pipeline()
    print("Fleet ML Pipeline completed:", json.dumps(res, indent=2))
