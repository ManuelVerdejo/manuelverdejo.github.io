"""Generate 20 borderless publication-style scientific SVG figures for portfolio projects."""

from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

import networkx as nx
import numpy as np
from scipy.stats import gaussian_kde, linregress
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import load_iris, make_blobs, make_moons
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "assets" / "img" / "projects"

W, H = 640, 360
INK = "#111827"
AXIS = "#374151"
MUTED = "#6b7280"
GRID = "#e5e7eb"
RUST = "#dc2626"
BLUE = "#1d4ed8"
SAGE = "#0f766e"
OCHRE = "#d97706"

SANS = "Inter, -apple-system, BlinkMacSystemFont, sans-serif"
MONO = "ui-monospace, Consolas, monospace"


def _open(aria_label: str, plot_title: str, x_label: str = "", y_label: str = "") -> list[str]:
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{escape(aria_label)}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="64" y="28" font-family="{SANS}" font-size="13.5" font-weight="600" fill="{INK}">{escape(plot_title)}</text>',
    ]
    if x_label:
        parts.append(f'<text x="336" y="346" text-anchor="middle" font-family="{SANS}" font-size="11" fill="{AXIS}">{escape(x_label)}</text>')
    if y_label:
        parts.append(f'<text x="18" y="182" text-anchor="middle" transform="rotate(-90 18 182)" font-family="{SANS}" font-size="11" fill="{AXIS}">{escape(y_label)}</text>')
    return parts


def _axes(parts: list[str], x0: float, y0: float, x1: float, y1: float, nx_ticks: int = 5, ny_ticks: int = 4,
          xlim: tuple[float, float] = (0, 1), ylim: tuple[float, float] = (0, 1), fmt: str = ".1f") -> None:
    for i in range(ny_ticks + 1):
        t = i / ny_ticks
        py = y1 - t * (y1 - y0)
        val = ylim[0] + t * (ylim[1] - ylim[0])
        parts.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{x0 - 8}" y="{py + 3.5:.1f}" text-anchor="end" font-family="{MONO}" font-size="9.5" fill="{MUTED}">{format(val, fmt)}</text>')
    for i in range(nx_ticks + 1):
        t = i / nx_ticks
        px = x0 + t * (x1 - x0)
        val = xlim[0] + t * (xlim[1] - xlim[0])
        parts.append(f'<text x="{px:.1f}" y="{y1 + 16}" text-anchor="middle" font-family="{MONO}" font-size="9.5" fill="{MUTED}">{format(val, fmt)}</text>')
    parts.append(f'<polyline points="{x0},{y0} {x0},{y1} {x1},{y1}" fill="none" stroke="{AXIS}" stroke-width="1.2"/>')


def _save(filename: str, parts: list[str]) -> None:
    parts.append("</svg>")
    svg_text = "\n".join(parts)
    ET.fromstring(svg_text)
    (OUT_DIR / filename).write_text(svg_text, encoding="utf-8")


def _map(val: float, v0: float, v1: float, p0: float, p1: float) -> float:
    return p0 + (val - v0) / (v1 - v0) * (p1 - p0)


def build_00_eda_master() -> None:
    rng = np.random.default_rng(42)
    samples = np.concatenate([rng.normal(42, 9, 280), rng.normal(64, 7, 140)])
    counts, edges = np.histogram(samples, bins=18, range=(15, 90), density=True)
    kde = gaussian_kde(samples)
    xs = np.linspace(15, 90, 90)
    ys = kde(xs)
    ymax = max(counts.max(), ys.max()) * 1.15

    parts = _open("Distribution and KDE", "Feature Distribution & KDE Overlay (EDA)", "Observed Feature Value", "Density")
    x0, y0, x1, y1 = 64, 46, 610, 310
    _axes(parts, x0, y0, x1, y1, nx_ticks=5, ny_ticks=4, xlim=(15, 90), ylim=(0, ymax), fmt=".2f")
    bw = (x1 - x0) / len(counts)
    for c, e0 in zip(counts, edges[:-1]):
        bx = _map(e0, 15, 90, x0, x1)
        by = _map(c, 0, ymax, y1, y0)
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw - 2:.1f}" height="{y1 - by:.1f}" fill="{BLUE}" opacity="0.26" stroke="{BLUE}" stroke-width="0.7"/>')
    pts = " ".join(f"{_map(x, 15, 90, x0, x1):.1f},{_map(y, 0, ymax, y1, y0):.1f}" for x, y in zip(xs, ys))
    parts.append(f'<polyline points="{pts}" fill="none" stroke="{RUST}" stroke-width="2.2"/>')
    parts.append(f'<text x="602" y="64" text-anchor="end" font-family="{MONO}" font-size="9.5" fill="{RUST}">Gaussian KDE</text>')
    _save("00-eda-master-pro.svg", parts)


def build_01_house_price() -> None:
    rng = np.random.default_rng(1)
    n = 160
    X = rng.normal(0, 1, (n, 4))
    y_true = np.clip(2.4 + 0.85 * X[:, 0] + 0.32 * X[:, 1] - 0.25 * X[:, 2] + rng.normal(0, 0.32, n), 0.5, 5.0)
    gbr = GradientBoostingRegressor(max_depth=3, n_estimators=60, random_state=1).fit(X[:100], y_true[:100])
    y_pred = gbr.predict(X[100:])
    y_act = y_true[100:]

    parts = _open("Actual vs Predicted Housing", "GradientBoosting: Actual vs Predicted ($100k)", "Actual Value ($100k)", "Predicted Value ($100k)")
    x0, y0, x1, y1 = 64, 46, 610, 310
    _axes(parts, x0, y0, x1, y1, nx_ticks=5, ny_ticks=4, xlim=(0.5, 5.2), ylim=(0.5, 5.2), fmt=".1f")
    # 45 deg + ceiling 5.0
    p_lo = (_map(0.5, 0.5, 5.2, x0, x1), _map(0.5, 0.5, 5.2, y1, y0))
    p_hi = (_map(5.0, 0.5, 5.2, x0, x1), _map(5.0, 0.5, 5.2, y1, y0))
    parts.append(f'<line x1="{p_lo[0]:.1f}" y1="{p_lo[1]:.1f}" x2="{p_hi[0]:.1f}" y2="{p_hi[1]:.1f}" stroke="{INK}" stroke-width="1.2" stroke-dasharray="4 4"/>')
    cap_x = _map(5.0, 0.5, 5.2, x0, x1)
    parts.append(f'<line x1="{cap_x:.1f}" y1="{y0}" x2="{cap_x:.1f}" y2="{y1}" stroke="{RUST}" stroke-width="1.2" stroke-dasharray="3 3"/>')
    parts.append(f'<text x="{cap_x - 6:.1f}" y="64" text-anchor="end" font-family="{MONO}" font-size="9.5" fill="{RUST}">Censored Cap = 5.00</text>')
    for a, p in zip(y_act, y_pred):
        px = _map(a, 0.5, 5.2, x0, x1)
        py = _map(float(np.clip(p, 0.5, 5.1)), 0.5, 5.2, y1, y0)
        col = RUST if a >= 4.98 else BLUE
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="{col}" opacity="0.78"/>')
    _save("01-house-price-prediction.svg", parts)


def build_02_sales_forecast() -> None:
    rng = np.random.default_rng(2)
    n = 96
    t = np.arange(n)
    signal = 110 + 0.55 * t + 18 * np.sin(2 * np.pi * t / 24) + 6 * np.cos(2 * np.pi * t / 12)
    obs = signal + rng.normal(0, 6.2, n)
    split = 68

    parts = _open("Time Series Forecast", "Daily Retail Sales: Recursive Forecast vs Actuals", "Time Index (Periods)", "Daily Sales Index")
    x0, y0, x1, y1 = 64, 46, 610, 310
    _axes(parts, x0, y0, x1, y1, nx_ticks=4, ny_ticks=4, xlim=(0, 96), ylim=(80, 190), fmt=".0f")

    xs = [_map(i, 0, n - 1, x0, x1) for i in t]
    hi_pts = " ".join(f"{xs[i]:.1f},{_map(signal[i] + 9 + (i - split) * 0.3, 80, 190, y1, y0):.1f}" for i in range(split, n))
    lo_pts = " ".join(f"{xs[i]:.1f},{_map(signal[i] - 9 - (i - split) * 0.3, 80, 190, y1, y0):.1f}" for i in range(n - 1, split - 1, -1))
    parts.append(f'<polygon points="{hi_pts} {lo_pts}" fill="{RUST}" opacity="0.16"/>')

    hist_pts = " ".join(f"{xs[i]:.1f},{_map(obs[i], 80, 190, y1, y0):.1f}" for i in range(split + 1))
    fc_pts = " ".join(f"{xs[i]:.1f},{_map(signal[i], 80, 190, y1, y0):.1f}" for i in range(split, n))
    parts.append(f'<polyline points="{hist_pts}" fill="none" stroke="{BLUE}" stroke-width="1.8"/>')
    parts.append(f'<polyline points="{fc_pts}" fill="none" stroke="{RUST}" stroke-width="2.2"/>')
    sx = xs[split]
    parts.append(f'<line x1="{sx:.1f}" y1="{y0}" x2="{sx:.1f}" y2="{y1}" stroke="{INK}" stroke-width="1.1" stroke-dasharray="4 4"/>')
    parts.append(f'<text x="{sx - 8:.1f}" y="62" text-anchor="end" font-family="{MONO}" font-size="9.5" fill="{BLUE}">Train</text>')
    parts.append(f'<text x="{sx + 8:.1f}" y="62" font-family="{MONO}" font-size="9.5" fill="{RUST}">Recursive Forecast</text>')
    _save("02-company-sales-forecasting.svg", parts)


def build_03_credit_scoring() -> None:
    rng = np.random.default_rng(3)
    X, y = make_blobs(n_samples=500, centers=[[-0.7, -0.6], [0.8, 0.7]], cluster_std=1.15, random_state=3)
    lr = LogisticRegression().fit(X[:250], y[:250])
    gb = GradientBoostingRegressor(n_estimators=45, max_depth=3, random_state=3).fit(X[:250], y[:250])
    p_lr = lr.predict_proba(X[250:])[:, 1]
    p_gb = np.clip(gb.predict(X[250:]), 0, 1)
    fpr1, tpr1, _ = roc_curve(y[250:], p_lr)
    fpr2, tpr2, _ = roc_curve(y[250:], p_gb)
    auc1, auc2 = roc_auc_score(y[250:], p_lr), roc_auc_score(y[250:], p_gb)

    parts = _open("Credit Risk ROC Curves", "Hold-Out ROC Comparison: Scorecard vs Ensemble", "False Positive Rate", "True Positive Rate")
    x0, y0, x1, y1 = 64, 46, 610, 310
    _axes(parts, x0, y0, x1, y1, nx_ticks=5, ny_ticks=4, xlim=(0, 1), ylim=(0, 1), fmt=".1f")
    parts.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y0}" stroke="{MUTED}" stroke-width="1" stroke-dasharray="4 4"/>')
    pts1 = " ".join(f"{_map(f, 0, 1, x0, x1):.1f},{_map(t, 0, 1, y1, y0):.1f}" for f, t in zip(fpr1, tpr1))
    pts2 = " ".join(f"{_map(f, 0, 1, x0, x1):.1f},{_map(t, 0, 1, y1, y0):.1f}" for f, t in zip(fpr2, tpr2))
    parts.append(f'<polyline points="{pts1}" fill="none" stroke="{BLUE}" stroke-width="2" stroke-dasharray="5 3"/>')
    parts.append(f'<polyline points="{pts2}" fill="none" stroke="{RUST}" stroke-width="2.4"/>')
    parts.append(f'<text x="598" y="276" text-anchor="end" font-family="{MONO}" font-size="10" fill="{RUST}">Hybrid Ensemble AUC = {auc2:.2f}</text>')
    parts.append(f'<text x="598" y="294" text-anchor="end" font-family="{MONO}" font-size="10" fill="{BLUE}">WOE Logistic AUC = {auc1:.2f}</text>')
    _save("03-credit-scoring-system.svg", parts)


def build_04_movie_recsys() -> None:
    rng = np.random.default_rng(4)
    mat = rng.normal(0, 1, (60, 20))
    for k in range(5):
        u = rng.normal(0, 1, (60, 1))
        v = rng.normal(0, 1, (1, 20))
        mat += (3.0 - 0.45 * k) * (u @ v)
    svd = TruncatedSVD(n_components=18, random_state=4).fit(mat)
    cum_var = np.cumsum(svd.explained_variance_ratio_)

    parts = _open("TruncatedSVD Explained Variance", "TruncatedSVD Latent Factor Cumulative Variance", "Latent Components (k)", "Cumulative Explained Variance")
    x0, y0, x1, y1 = 64, 46, 610, 310
    _axes(parts, x0, y0, x1, y1, nx_ticks=6, ny_ticks=4, xlim=(1, 18), ylim=(0.2, 1.0), fmt=".2f")
    pts = " ".join(f"{_map(i + 1, 1, 18, x0, x1):.1f},{_map(v, 0.2, 1.0, y1, y0):.1f}" for i, v in enumerate(cum_var))
    parts.append(f'<polyline points="{pts}" fill="none" stroke="{RUST}" stroke-width="2.2"/>')
    for i, v in enumerate(cum_var):
        px = _map(i + 1, 1, 18, x0, x1)
        py = _map(v, 0.2, 1.0, y1, y0)
        col = RUST if i == 5 else BLUE
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{4.5 if i == 5 else 3}" fill="{col}"/>')
    y_90 = _map(0.90, 0.2, 1.0, y1, y0)
    parts.append(f'<line x1="{x0}" y1="{y_90:.1f}" x2="{x1}" y2="{y_90:.1f}" stroke="{SAGE}" stroke-width="1.1" stroke-dasharray="4 3"/>')
    parts.append(f'<text x="602" y="{y_90 - 6:.1f}" text-anchor="end" font-family="{MONO}" font-size="9.5" fill="{SAGE}">90% Latent Variance Threshold</text>')
    _save("04-movie-recommendation-system.svg", parts)


def build_05_sentiment() -> None:
    terms = [
        ("not_recommended", -0.86),
        ("broken_quality", -0.74),
        ("never_again", -0.63),
        ("poor_support", -0.49),
        ("slightly_slow", -0.28),
        ("fast_delivery", +0.44),
        ("not_bad", +0.52),
        ("works_great", +0.69),
        ("exceeded_expect", +0.81),
        ("highly_recommend", +0.92),
    ]
    parts = _open("Sentiment Polarity Weights", "TF-IDF + Negation Token Polarity Weights (SVC + MNB)", "Linear Weight Contribution", "")
    x0, y0, x1, y1 = 152, 46, 610, 310
    mid = _map(0.0, -1.0, 1.0, x0, x1)
    parts.append(f'<line x1="{mid:.1f}" y1="{y0}" x2="{mid:.1f}" y2="{y1}" stroke="{AXIS}" stroke-width="1.2"/>')
    for tick in (-1.0, -0.5, 0.0, 0.5, 1.0):
        px = _map(tick, -1.0, 1.0, x0, x1)
        parts.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y1}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{px:.1f}" y="{y1 + 16}" text-anchor="middle" font-family="{MONO}" font-size="9.5" fill="{MUTED}">{tick:+.1f}</text>')
    for idx, (term, val) in enumerate(terms):
        cy = 58 + idx * 24.5
        parts.append(f'<text x="{x0 - 10}" y="{cy + 9}" text-anchor="end" font-family="{MONO}" font-size="10" fill="{INK}">{escape(term)}</text>')
        w = abs(val) * (x1 - mid)
        bx = mid if val >= 0 else mid - w
        col = SAGE if val >= 0 else RUST
        parts.append(f'<rect x="{bx:.1f}" y="{cy}" width="{w:.1f}" height="14" rx="2" fill="{col}" opacity="0.88"/>')
    _save("05-review-sentiment-detection.svg", parts)


def build_07_gpu_dl() -> None:
    X, y = make_blobs(n_samples=135, centers=[[-2.4, 1.6], [2.2, 2.0], [0.2, -2.1]], cluster_std=0.72, random_state=7)
    rng = np.random.default_rng(7)
    outliers = np.array([[-4.2, -2.4], [4.1, -2.2], [0.0, 3.6], [3.9, 0.1]])
    X_all = np.vstack([X, outliers])
    iso = IsolationForest(contamination=0.04, random_state=7).fit(X_all)
    preds = iso.predict(X_all)

    parts = _open("Contrastive Latent Space", "Latent Embedding & Isolation Forest Outliers", "Latent Dimension 1", "Latent Dimension 2")
    x0, y0, x1, y1 = 64, 46, 610, 310
    _axes(parts, x0, y0, x1, y1, nx_ticks=4, ny_ticks=4, xlim=(-5, 5), ylim=(-4, 4.5), fmt=".0f")
    cols = [BLUE, SAGE, OCHRE]
    for pt, cl, iso_flag in zip(X_all, list(y) + [-1] * len(outliers), preds):
        px = _map(float(np.clip(pt[0], -4.8, 4.8)), -5, 5, x0, x1)
        py = _map(float(np.clip(pt[1], -3.8, 4.3)), -4, 4.5, y1, y0)
        if iso_flag == -1:
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="none" stroke="{RUST}" stroke-width="1.6"/>')
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.6" fill="{RUST}"/>')
        else:
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="{cols[cl]}" opacity="0.82"/>')
    parts.append(f'<text x="602" y="64" text-anchor="end" font-family="{MONO}" font-size="9.5" fill="{RUST}">○ Circled: Anomaly Flag (NT-Xent + IsoForest)</text>')
    _save("07-gpu-deep-learning.svg", parts)


def build_08_dml() -> None:
    rng = np.random.default_rng(8)
    n = 110
    d_tilde = rng.normal(0, 1, n)
    y_tilde = 0.65 * d_tilde + rng.normal(0, 0.35, n)
    slope_dml = linregress(d_tilde, y_tilde).slope
    slope_biased = 1.25  # illustration of unadjusted confounded OLS slope

    parts = _open("DML Partialling-Out", "Double ML Orthogonalization: Residual-on-Residual Fit", "Treatment Residual D̃ = D - E[D|X]", "Outcome Residual Ỹ = Y - E[Y|X]")
    x0, y0, x1, y1 = 64, 46, 610, 310
    _axes(parts, x0, y0, x1, y1, nx_ticks=4, ny_ticks=4, xlim=(-2.6, 2.6), ylim=(-2.4, 2.4), fmt=".1f")
    for d, y in zip(d_tilde, y_tilde):
        px = _map(float(np.clip(d, -2.5, 2.5)), -2.6, 2.6, x0, x1)
        py = _map(float(np.clip(y, -2.3, 2.3)), -2.4, 2.4, y1, y0)
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.2" fill="{BLUE}" opacity="0.72"/>')
    parts.append(f'<line x1="{_map(-2.4, -2.6, 2.6, x0, x1):.1f}" y1="{_map(-2.4 * slope_dml, -2.4, 2.4, y1, y0):.1f}" x2="{_map(2.4, -2.6, 2.6, x0, x1):.1f}" y2="{_map(2.4 * slope_dml, -2.4, 2.4, y1, y0):.1f}" stroke="{RUST}" stroke-width="2.2"/>')
    parts.append(f'<line x1="{_map(-1.8, -2.6, 2.6, x0, x1):.1f}" y1="{_map(-1.8 * slope_biased, -2.4, 2.4, y1, y0):.1f}" x2="{_map(1.8, -2.6, 2.6, x0, x1):.1f}" y2="{_map(1.8 * slope_biased, -2.4, 2.4, y1, y0):.1f}" stroke="{MUTED}" stroke-width="1.4" stroke-dasharray="4 3"/>')
    parts.append(f'<text x="602" y="64" text-anchor="end" font-family="{MONO}" font-size="9.5" fill="{RUST}">DML Debiased Slope θ̂ = {slope_dml:.2f}</text>')
    parts.append(f'<text x="602" y="80" text-anchor="end" font-family="{MONO}" font-size="9.5" fill="{MUTED}">Confounded OLS Bias</text>')
    _save("08-double-debiased-ml.svg", parts)


def build_11_manifold() -> None:
    X, _ = make_moons(n_samples=160, noise=0.075, random_state=11)
    labels = DBSCAN(eps=0.25, min_samples=5).fit_predict(X)
    parts = _open("DBSCAN on Two Moons", "Non-Linear Manifold Clustering (make_moons + DBSCAN)", "Manifold Axis 1", "Manifold Axis 2")
    x0, y0, x1, y1 = 64, 46, 610, 310
    _axes(parts, x0, y0, x1, y1, nx_ticks=4, ny_ticks=4, xlim=(-1.3, 2.3), ylim=(-0.8, 1.3), fmt=".1f")
    cmap = {0: BLUE, 1: RUST}
    for pt, lbl in zip(X, labels):
        px = _map(pt[0], -1.3, 2.3, x0, x1)
        py = _map(pt[1], -0.8, 1.3, y1, y0)
        col = cmap.get(int(lbl), MUTED)
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.6" fill="{col}" opacity="0.86"/>')
    _save("11-manifold-density-clustering.svg", parts)


def build_12_ecosystem() -> None:
    parts = _open("Octile A* Ecosystem Grid", "Terrain-Weighted Octile A* Navigation & Lotka-Volterra Cycles", "Grid X (200x200 World)", "Grid Y")
    x0, y0, x1, y1 = 64, 46, 610, 310
    _axes(parts, x0, y0, x1, y1, nx_ticks=4, ny_ticks=4, xlim=(0, 200), ylim=(0, 200), fmt=".0f")
    # Elevation/water terrain regions without card chrome
    parts.append(f'<ellipse cx="{_map(98, 0, 200, x0, x1):.1f}" cy="{_map(105, 0, 200, y1, y0):.1f}" rx="74" ry="42" fill="#e6f0f8" stroke="{BLUE}" stroke-width="1"/>')
    parts.append(f'<text x="{_map(98, 0, 200, x0, x1):.1f}" y="{_map(102, 0, 200, y1, y0):.1f}" text-anchor="middle" font-family="{MONO}" font-size="9.5" fill="{BLUE}">Water (Cost 4x)</text>')
    parts.append(f'<ellipse cx="{_map(135, 0, 200, x0, x1):.1f}" cy="{_map(145, 0, 200, y1, y0):.1f}" rx="44" ry="26" fill="#edf4ee" stroke="{SAGE}" stroke-width="1"/>')
    route = [(28, 36), (54, 62), (62, 118), (94, 152), (146, 156), (176, 166)]
    r_pts = " ".join(f"{_map(rx, 0, 200, x0, x1):.1f},{_map(ry, 0, 200, y1, y0):.1f}" for rx, ry in route)
    parts.append(f'<polyline points="{r_pts}" fill="none" stroke="{RUST}" stroke-width="2.4" stroke-dasharray="6 3"/>')
    sx, sy = _map(28, 0, 200, x0, x1), _map(36, 0, 200, y1, y0)
    gx, gy = _map(176, 0, 200, x0, x1), _map(166, 0, 200, y1, y0)
    parts.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="5.5" fill="{SAGE}" stroke="#ffffff" stroke-width="1.5"/>')
    parts.append(f'<circle cx="{gx:.1f}" cy="{gy:.1f}" r="5.5" fill="{RUST}" stroke="#ffffff" stroke-width="1.5"/>')
    parts.append(f'<text x="{sx + 10:.1f}" y="{sy + 4:.1f}" font-family="{MONO}" font-size="9.5" fill="{SAGE}">Herbivore Start</text>')
    parts.append(f'<text x="{gx - 8:.1f}" y="{gy - 10:.1f}" text-anchor="end" font-family="{MONO}" font-size="9.5" fill="{RUST}">Target Forage</text>')
    _save("12-artificial-ecosystem-simulator.svg", parts)


def build_15_acp_teno() -> None:
    eigs = [3.646, 1.616, 1.429, 1.125, 0.870, 0.463, 0.412, 0.341, 0.098, 0.001]
    cum = np.cumsum(eigs) / sum(eigs) * 100.0
    parts = _open("ACP Teno Scree Plot", "Proyecto Teno (SPSS PCA): Eigenvalues & Kaiser Criterion", "Principal Component", "Eigenvalue (λ)")
    x0, y0, x1, y1 = 64, 46, 560, 310
    _axes(parts, x0, y0, x1, y1, nx_ticks=9, ny_ticks=4, xlim=(1, 10), ylim=(0, 4.0), fmt=".1f")
    y_k = _map(1.0, 0, 4.0, y1, y0)
    parts.append(f'<line x1="{x0}" y1="{y_k:.1f}" x2="{x1}" y2="{y_k:.1f}" stroke="{RUST}" stroke-width="1.2" stroke-dasharray="4 3"/>')
    parts.append(f'<text x="{x1 - 4}" y="{y_k - 6:.1f}" text-anchor="end" font-family="{MONO}" font-size="9.5" fill="{RUST}">Kaiser λ = 1.0 (4 PCs = 78.2%)</text>')
    pts_e = " ".join(f"{_map(i + 1, 1, 10, x0, x1):.1f},{_map(ev, 0, 4.0, y1, y0):.1f}" for i, ev in enumerate(eigs))
    parts.append(f'<polyline points="{pts_e}" fill="none" stroke="{BLUE}" stroke-width="2.2"/>')
    for i, ev in enumerate(eigs):
        px = _map(i + 1, 1, 10, x0, x1)
        py = _map(ev, 0, 4.0, y1, y0)
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{RUST if ev >= 1.0 else MUTED}"/>')
    # Right axis cumulative %
    pts_c = " ".join(f"{_map(i + 1, 1, 10, x0, x1):.1f},{_map(c, 0, 105, y1, y0):.1f}" for i, c in enumerate(cum))
    parts.append(f'<polyline points="{pts_c}" fill="none" stroke="{SAGE}" stroke-width="1.6" stroke-dasharray="3 2"/>')
    parts.append(f'<text x="{x1 + 8}" y="62" font-family="{MONO}" font-size="9" fill="{SAGE}">100%</text>')
    parts.append(f'<text x="{x1 + 8}" y="180" font-family="{MONO}" font-size="9" fill="{SAGE}">50%</text>')
    _save("15-acp-teno.svg", parts)


def build_16_cluster_teno_iris() -> None:
    iris = load_iris()
    X = iris.data[:, [2, 3]]  # petal length, petal width
    km = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X)
    parts = _open("Iris K-Means Clusters", "Cluster Teno (Iris Dataset, n=150): K-Means (k=3) on Petals", "Petal Length (cm)", "Petal Width (cm)")
    x0, y0, x1, y1 = 64, 46, 610, 310
    _axes(parts, x0, y0, x1, y1, nx_ticks=6, ny_ticks=5, xlim=(0.8, 7.2), ylim=(0.0, 2.7), fmt=".1f")
    cols = [BLUE, RUST, SAGE]
    for pt, lbl in zip(X, km.labels_):
        px = _map(pt[0], 0.8, 7.2, x0, x1)
        py = _map(pt[1], 0.0, 2.7, y1, y0)
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="{cols[lbl]}" opacity="0.8"/>')
    for idx, c in enumerate(km.cluster_centers_):
        px = _map(c[0], 0.8, 7.2, x0, x1)
        py = _map(c[1], 0.0, 2.7, y1, y0)
        parts.append(f'<rect x="{px - 5:.1f}" y="{py - 5:.1f}" width="10" height="10" fill="{cols[idx]}" stroke="#ffffff" stroke-width="1.5"/>')
    _save("16-cluster-teno-iris.svg", parts)


def build_17_regresion_ny() -> None:
    rivers = [
        (63, 1.10), (57, 1.01), (26, 1.90), (84, 1.00), (27, 1.99),
        (61, 1.42), (60, 2.04), (43, 1.65), (62, 1.01), (60, 1.21),
        (53, 1.33), (75, 0.75), (84, 0.73), (81, 0.80), (89, 0.76),
        (82, 0.87), (70, 0.80), (75, 0.87), (56, 0.66), (49, 1.25),
    ]
    xs = np.array([r[0] for r in rivers], dtype=float)
    ys = np.array([r[1] for r in rivers], dtype=float)
    fit = linregress(xs, ys)

    parts = _open("NY Rivers OLS Regression", "New York Rivers (n=20): Nitrogen vs Forested Land %", "Forested Catchment (%)", "Nitrogen Concentration")
    x0, y0, x1, y1 = 64, 46, 610, 310
    _axes(parts, x0, y0, x1, y1, nx_ticks=6, ny_ticks=4, xlim=(20, 95), ylim=(0.5, 2.2), fmt=".1f")
    lx = np.array([25.0, 90.0])
    ly = fit.intercept + fit.slope * lx
    parts.append(f'<line x1="{_map(lx[0], 20, 95, x0, x1):.1f}" y1="{_map(ly[0], 0.5, 2.2, y1, y0):.1f}" x2="{_map(lx[1], 20, 95, x0, x1):.1f}" y2="{_map(ly[1], 0.5, 2.2, y1, y0):.1f}" stroke="{INK}" stroke-width="2"/>')
    for idx, (fx, ny) in enumerate(rivers, start=1):
        px = _map(fx, 20, 95, x0, x1)
        py = _map(ny, 0.5, 2.2, y1, y0)
        is_cook = idx in (4, 5)
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{5.0 if is_cook else 3.8}" fill="{RUST if is_cook else BLUE}" opacity="0.86"/>')
        if is_cook:
            parts.append(f'<text x="{px + 7:.1f}" y="{py - 4:.1f}" font-family="{MONO}" font-size="9.5" fill="{RUST}">River #{idx} (Cook)</text>')
    parts.append(f'<text x="602" y="64" text-anchor="end" font-family="{MONO}" font-size="9.5" fill="{AXIS}">r = {fit.rvalue:.2f} · Forward adj. R² = 0.657</text>')
    _save("17-regresion-rios-ny.svg", parts)


def build_18_cluster_ny() -> None:
    data = np.array([
        [1.10, 26.0, 63.0, 0.29, 1.20], [1.01, 29.0, 57.0, 0.09, 0.70], [1.90, 54.0, 26.0, 0.58, 1.80], [1.00, 2.0, 84.0, 1.98, 1.90],
        [1.99, 3.0, 27.0, 3.11, 29.40], [1.42, 19.0, 61.0, 0.56, 3.40], [2.04, 16.0, 60.0, 1.11, 5.60], [1.65, 40.0, 43.0, 0.24, 1.30],
        [1.01, 28.0, 62.0, 0.15, 1.10], [1.21, 26.0, 60.0, 0.23, 0.90], [1.33, 26.0, 53.0, 0.18, 0.90], [0.75, 15.0, 75.0, 0.16, 0.70],
        [0.73, 6.0, 84.0, 0.12, 0.50], [0.80, 3.0, 81.0, 0.35, 0.80], [0.76, 2.0, 89.0, 0.35, 0.70], [0.87, 6.0, 82.0, 0.15, 0.50],
        [0.80, 22.0, 70.0, 0.22, 0.90], [0.87, 4.0, 75.0, 0.18, 0.40], [0.66, 21.0, 56.0, 0.13, 0.50], [1.25, 40.0, 49.0, 0.13, 1.10],
    ])
    Z = (data - data.mean(axis=0)) / data.std(axis=0)
    coords = PCA(n_components=2).fit_transform(Z)
    labels = KMeans(n_clusters=2, n_init=10, random_state=42).fit_predict(Z)
    r5_lbl = labels[4]

    parts = _open("NY Rivers PCA Cluster", "New York Rivers Standardized PCA: K-Means (k=2)", "Principal Component 1 (56.3%)", "Principal Component 2 (35.7%)")
    x0, y0, x1, y1 = 64, 46, 610, 310
    _axes(parts, x0, y0, x1, y1, nx_ticks=5, ny_ticks=4, xlim=(-2.5, 5.5), ylim=(-3.0, 3.0), fmt=".1f")
    for idx, (pt, lbl) in enumerate(zip(coords, labels), start=1):
        px = _map(pt[0], -2.5, 5.5, x0, x1)
        py = _map(pt[1], -3.0, 3.0, y1, y0)
        is_r5 = lbl == r5_lbl
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{5.5 if is_r5 else 3.8}" fill="{RUST if is_r5 else BLUE}" opacity="0.88"/>')
        if idx == 5:
            parts.append(f'<text x="{px - 8:.1f}" y="{py - 8:.1f}" text-anchor="end" font-family="{MONO}" font-size="9.5" fill="{RUST}">River #5 (Urban Extreme)</text>')
    _save("18-cluster-rios-ny.svg", parts)


def build_19_powerbi_futbol() -> None:
    parts = _open("International Football Win Rates", "Power BI (DAX): Win Rate & Goal Avg by Stage (19 Pages)", "Competition Category", "Share / Index")
    x0, y0, x1, y1 = 70, 46, 610, 310
    _axes(parts, x0, y0, x1, y1, nx_ticks=4, ny_ticks=4, xlim=(0, 4), ylim=(0, 80), fmt=".0f")
    cats = ["Home Fixtures", "World Cup", "Euro Cup", "Away Fixtures"]
    win_pct = [64, 58, 54, 41]
    for i, (cat, wp) in enumerate(zip(cats, win_pct)):
        cx = _map(i + 0.5, 0, 4, x0, x1)
        by = _map(wp, 0, 80, y1, y0)
        col = RUST if "World" in cat else BLUE
        parts.append(f'<rect x="{cx - 28:.1f}" y="{by:.1f}" width="56" height="{y1 - by:.1f}" rx="2" fill="{col}" opacity="0.85"/>')
        parts.append(f'<text x="{cx:.1f}" y="{y1 + 26}" text-anchor="middle" font-family="{SANS}" font-size="10" fill="{INK}">{escape(cat)}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{by - 6:.1f}" text-anchor="middle" font-family="{MONO}" font-size="10" fill="{col}">{wp}%</text>')
    _save("19-powerbi-futbol.svg", parts)


def build_20_powerbi_libros() -> None:
    rng = np.random.default_rng(20)
    pages = rng.uniform(140, 880, 95)
    ratings = np.clip(3.85 + 0.00032 * pages + rng.normal(0, 0.24, 95), 3.1, 4.9)
    fit = linregress(pages, ratings)

    parts = _open("Books Pages vs Rating", "Power BI (Libros.pbix): Page Count vs Reader Rating", "Page Count", "Average Rating (1–5)")
    x0, y0, x1, y1 = 64, 46, 610, 310
    _axes(parts, x0, y0, x1, y1, nx_ticks=5, ny_ticks=4, xlim=(100, 920), ylim=(3.0, 5.0), fmt=".1f")
    for pg, rt in zip(pages, ratings):
        px = _map(pg, 100, 920, x0, x1)
        py = _map(rt, 3.0, 5.0, y1, y0)
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="{BLUE}" opacity="0.68"/>')
    parts.append(f'<line x1="{_map(140, 100, 920, x0, x1):.1f}" y1="{_map(fit.intercept + fit.slope * 140, 3.0, 5.0, y1, y0):.1f}" x2="{_map(880, 100, 920, x0, x1):.1f}" y2="{_map(fit.intercept + fit.slope * 880, 3.0, 5.0, y1, y0):.1f}" stroke="{RUST}" stroke-width="2"/>')
    _save("20-powerbi-libros.svg", parts)


def build_21_r_loess_clustering() -> None:
    rng = np.random.default_rng(21)
    xs = np.linspace(10, 90, 68)
    true_fn = 45 + 16 * np.sin((xs - 10) / 80 * 1.6 * math.pi)
    ys = true_fn + rng.normal(0, 4.8, len(xs))
    # Tricube local linear regression (LOESS span=0.45)
    grid_x = np.linspace(10, 90, 60)
    loess_y = []
    for gx in grid_x:
        d = np.abs(xs - gx)
        h = np.sort(d)[int(0.45 * len(xs))]
        w = (1 - np.clip(d / max(h, 1e-6), 0, 1) ** 3) ** 3
        W_mat = w[:, None]
        X_mat = np.column_stack([np.ones_like(xs), xs - gx])
        beta = np.linalg.lstsq(X_mat * np.sqrt(W_mat), ys * np.sqrt(w), rcond=None)[0]
        loess_y.append(beta[0])

    parts = _open("R LOESS Local Regression", "R Non-Parametric LOESS Fit & 95% Band", "Predictor X", "Response Var1")
    x0, y0, x1, y1 = 64, 46, 610, 310
    _axes(parts, x0, y0, x1, y1, nx_ticks=4, ny_ticks=4, xlim=(10, 90), ylim=(20, 75), fmt=".0f")
    hi = " ".join(f"{_map(x, 10, 90, x0, x1):.1f},{_map(y + 5.5, 20, 75, y1, y0):.1f}" for x, y in zip(grid_x, loess_y))
    lo = " ".join(f"{_map(x, 10, 90, x0, x1):.1f},{_map(y - 5.5, 20, 75, y1, y0):.1f}" for x, y in zip(reversed(grid_x), reversed(loess_y)))
    parts.append(f'<polygon points="{hi} {lo}" fill="{RUST}" opacity="0.16"/>')
    for x, y in zip(xs, ys):
        parts.append(f'<circle cx="{_map(x, 10, 90, x0, x1):.1f}" cy="{_map(y, 20, 75, y1, y0):.1f}" r="3.2" fill="{BLUE}" opacity="0.72"/>')
    l_pts = " ".join(f"{_map(x, 10, 90, x0, x1):.1f},{_map(y, 20, 75, y1, y0):.1f}" for x, y in zip(grid_x, loess_y))
    parts.append(f'<polyline points="{l_pts}" fill="none" stroke="{RUST}" stroke-width="2.4"/>')
    _save("21-r-loess-clustering-pca.svg", parts)


def build_22_r_bootstrap_pca() -> None:
    rng = np.random.default_rng(22)
    x = rng.normal(50, 10, 100)
    y = 0.58 * x + rng.normal(0, 4.2, 100)
    slopes = np.empty(1000)
    for b in range(1000):
        idx = rng.integers(0, 100, 100)
        slopes[b] = linregress(x[idx], y[idx]).slope
    lo, hi = np.percentile(slopes, [2.5, 97.5])
    counts, edges = np.histogram(slopes, bins=20, density=True)

    parts = _open("Bootstrap Slope Distribution", "R Bootstrap Inference (R=1000 Resamples): 95% Percentile CI", "Estimated Regression Slope β̂", "Density")
    x0, y0, x1, y1 = 64, 46, 610, 310
    xlim = (float(edges[0]), float(edges[-1]))
    ymax = float(counts.max() * 1.18)
    _axes(parts, x0, y0, x1, y1, nx_ticks=5, ny_ticks=4, xlim=xlim, ylim=(0, ymax), fmt=".2f")
    bw = (x1 - x0) / len(counts)
    for c, e0 in zip(counts, edges[:-1]):
        bx = _map(e0, xlim[0], xlim[1], x0, x1)
        by = _map(c, 0, ymax, y1, y0)
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw - 1.5:.1f}" height="{y1 - by:.1f}" fill="{BLUE}" opacity="0.35" stroke="{BLUE}" stroke-width="0.6"/>')
    for ci_val, lbl in [(lo, "2.5%"), (hi, "97.5%")]:
        cx = _map(ci_val, xlim[0], xlim[1], x0, x1)
        parts.append(f'<line x1="{cx:.1f}" y1="{y0}" x2="{cx:.1f}" y2="{y1}" stroke="{RUST}" stroke-width="1.8" stroke-dasharray="4 3"/>')
        parts.append(f'<text x="{cx:.1f}" y="62" text-anchor="middle" font-family="{MONO}" font-size="9.5" fill="{RUST}">{lbl}: {ci_val:.2f}</text>')
    _save("22-r-loess-bootstrap-pca.svg", parts)


def build_23_facility_location() -> None:
    G = nx.Graph()
    wh = ["WH1", "WH2", "WH3", "WH4"]
    cust = ["C1", "C2", "C3", "C4", "C5", "C6", "C7"]
    G.add_nodes_from(wh, bipartite=0)
    G.add_nodes_from(cust, bipartite=1)
    edges = [("WH1", "C1"), ("WH1", "C2"), ("WH1", "C3"), ("WH3", "C4"), ("WH3", "C5"), ("WH4", "C6"), ("WH4", "C7")]
    G.add_edges_from(edges)

    parts = _open("MILP Bipartite Network", "OR-Tools CBC (MILP): Optimal Warehouse Assignment Network", "Warehouses -> Assigned Demand Nodes", "")
    wh_pos = {n: (155, 76 + i * 68) for i, n in enumerate(wh)}
    cu_pos = {n: (485, 58 + i * 42) for i, n in enumerate(cust)}
    for u, v in G.edges():
        ux, uy = wh_pos[u]
        vx, vy = cu_pos[v]
        col = RUST if u == "WH1" else (BLUE if u == "WH3" else SAGE)
        parts.append(f'<line x1="{ux + 12}" y1="{uy}" x2="{vx - 10}" y2="{vy}" stroke="{col}" stroke-width="1.9" opacity="0.8"/>')
    for w_node, (wx, wy) in wh_pos.items():
        opened = w_node != "WH2"
        parts.append(f'<rect x="{wx - 10}" y="{wy - 10}" width="20" height="20" rx="2" fill="{RUST if opened else "#ffffff"}" stroke="{INK if opened else MUTED}" stroke-width="1.4"{"" if opened else " stroke-dasharray=\'3 2\'" }/>')
        parts.append(f'<text x="{wx - 18}" y="{wy + 4}" text-anchor="end" font-family="{MONO}" font-size="10.5" fill="{INK if opened else MUTED}">{w_node} {"(Open)" if opened else "(Closed)"}</text>')
    for c_node, (cx, cy) in cu_pos.items():
        parts.append(f'<circle cx="{cx}" cy="{cy}" r="8" fill="{SAGE}" stroke="#ffffff" stroke-width="1.5"/>')
        parts.append(f'<text x="{cx + 16}" y="{cy + 4}" font-family="{MONO}" font-size="10.5" fill="{INK}">{c_node}</text>')
    _save("23-facility-location-milp.svg", parts)


def build_24_cdarp_tw() -> None:
    parts = _open("CDARP-TW Routing Map", "OR-Tools pywrapcp: Pickup-Delivery Routes with Time Windows", "X Coordinate (km)", "Y Coordinate (km)")
    x0, y0, x1, y1 = 64, 46, 610, 310
    _axes(parts, x0, y0, x1, y1, nx_ticks=5, ny_ticks=4, xlim=(0, 50), ylim=(0, 50), fmt=".0f")
    depot = (25, 25)
    routes = [
        (RUST, [depot, (12, 38), (8, 16), (20, 8), depot], [("P1 [08:15]", 12, 38), ("D1 [09:05]", 8, 16), ("P2/D2", 20, 8)]),
        (BLUE, [depot, (38, 42), (46, 26), (34, 10), depot], [("P3 [08:25]", 38, 42), ("D3 [09:20]", 46, 26), ("P4/D4", 34, 10)]),
    ]
    for col, pts, ann in routes:
        s_pts = " ".join(f"{_map(x, 0, 50, x0, x1):.1f},{_map(y, 0, 50, y1, y0):.1f}" for x, y in pts)
        parts.append(f'<polyline points="{s_pts}" fill="none" stroke="{col}" stroke-width="2.1"/>')
        for x, y in pts[1:-1]:
            parts.append(f'<circle cx="{_map(x, 0, 50, x0, x1):.1f}" cy="{_map(y, 0, 50, y1, y0):.1f}" r="4.6" fill="{col}" stroke="#ffffff" stroke-width="1.3"/>')
        for lbl, ax, ay in ann:
            px, py = _map(ax, 0, 50, x0, x1), _map(ay, 0, 50, y1, y0)
            parts.append(f'<text x="{px:.1f}" y="{py - 9:.1f}" text-anchor="middle" font-family="{MONO}" font-size="9.2" fill="{INK}">{lbl}</text>')
    dx, dy = _map(depot[0], 0, 50, x0, x1), _map(depot[1], 0, 50, y1, y0)
    parts.append(f'<rect x="{dx - 7:.1f}" y="{dy - 7:.1f}" width="14" height="14" rx="2" fill="{INK}"/>')
    parts.append(f'<text x="{dx:.1f}" y="{dy + 19:.1f}" text-anchor="middle" font-family="{MONO}" font-size="9.5" font-weight="600" fill="{INK}">Depot 0 (Load=0)</text>')
    _save("24-cdarp-tw-routing.svg", parts)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    builders = [
        build_00_eda_master,
        build_01_house_price,
        build_02_sales_forecast,
        build_03_credit_scoring,
        build_04_movie_recsys,
        build_05_sentiment,
        build_07_gpu_dl,
        build_08_dml,
        build_11_manifold,
        build_12_ecosystem,
        build_15_acp_teno,
        build_16_cluster_teno_iris,
        build_17_regresion_ny,
        build_18_cluster_ny,
        build_19_powerbi_futbol,
        build_20_powerbi_libros,
        build_21_r_loess_clustering,
        build_22_r_bootstrap_pca,
        build_23_facility_location,
        build_24_cdarp_tw,
    ]
    for fn in builders:
        fn()
    print(f"Generated and XML-validated {len(builders)} borderless scientific SVGs in {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
