"""End-to-end Product A/B Testing & Experimentation Framework (CUPED, Novelty & Holm-Bonferroni)."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
FIGURES_DIR = BASE_DIR / "figures"


def _fmt_p(p: float) -> str:
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"


def required_sample_size_per_arm(
    baseline_cr: float,
    relative_mde: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Two-sided z-test sample size per variant."""
    p1 = baseline_cr
    p2 = min(0.999, baseline_cr * (1.0 + relative_mde))
    delta = abs(p2 - p1)
    if delta <= 0:
        raise ValueError("MDE must produce a non-zero difference.")
    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(stats.norm.ppf(power))
    p_bar = 0.5 * (p1 + p2)
    num = (z_alpha * math.sqrt(2.0 * p_bar * (1.0 - p_bar)) + z_beta * math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))) ** 2
    return int(math.ceil(num / (delta ** 2)))


def check_srm(n_control: int, n_treatment: int, expected_ratio: float = 0.5) -> dict:
    """Chi-square goodness-of-fit test for Sample Ratio Mismatch (threshold p < 0.01)."""
    total = n_control + n_treatment
    exp_c = total * expected_ratio
    exp_t = total * (1.0 - expected_ratio)
    chi2, p_val = stats.chisquare([n_control, n_treatment], f_exp=[exp_c, exp_t])
    return {
        "n_control": int(n_control),
        "n_treatment": int(n_treatment),
        "control_share_pct": round(100.0 * n_control / max(total, 1), 3),
        "treatment_share_pct": round(100.0 * n_treatment / max(total, 1), 3),
        "chi2": round(float(chi2), 4),
        "p_value": round(float(p_val), 5),
        "srm_detected": bool(p_val < 0.01),
    }


def two_proportion_ztest(c_conv: int, c_n: int, t_conv: int, t_n: int, alpha: float = 0.05) -> dict:
    """Two-proportion z-test with unpooled 95% Wald confidence interval."""
    p_c = c_conv / c_n
    p_t = t_conv / t_n
    diff = p_t - p_c
    p_pool = (c_conv + t_conv) / (c_n + t_n)
    se_pool = math.sqrt(max(p_pool * (1.0 - p_pool) * (1.0 / c_n + 1.0 / t_n), 1e-12))
    z_stat = diff / se_pool
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))

    se_unpooled = math.sqrt(max(p_c * (1.0 - p_c) / c_n + p_t * (1.0 - p_t) / t_n, 1e-12))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    ci_low = diff - z_crit * se_unpooled
    ci_high = diff + z_crit * se_unpooled
    return {
        "control_rate": p_c,
        "treatment_rate": p_t,
        "abs_lift_pp": diff * 100.0,
        "rel_lift_pct": (diff / p_c * 100.0) if p_c > 0 else 0.0,
        "z_stat": z_stat,
        "p_value": p_val,
        "ci_low_pp": ci_low * 100.0,
        "ci_high_pp": ci_high * 100.0,
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni family-wise error rate adjustment."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted


def compute_cuped(y: np.ndarray, x: np.ndarray, is_treatment: np.ndarray) -> dict:
    """Apply CUPED variance reduction on continuous outcome y using pre-experiment covariate x."""
    var_x = float(np.var(x, ddof=1))
    cov_yx = float(np.cov(y, x, ddof=1)[0, 1]) if var_x > 1e-12 else 0.0
    theta = cov_yx / var_x if var_x > 1e-12 else 0.0
    y_cuped = y - theta * (x - float(np.mean(x)))

    y_c, y_t = y[~is_treatment], y[is_treatment]
    yc_c, yc_t = y_cuped[~is_treatment], y_cuped[is_treatment]

    raw_diff = float(np.mean(y_t) - np.mean(y_c))
    raw_se = float(math.sqrt(np.var(y_t, ddof=1) / len(y_t) + np.var(y_c, ddof=1) / len(y_c)))
    _, raw_p = stats.ttest_ind(y_t, y_c, equal_var=False)

    cuped_diff = float(np.mean(yc_t) - np.mean(yc_c))
    cuped_se = float(math.sqrt(np.var(yc_t, ddof=1) / len(yc_t) + np.var(yc_c, ddof=1) / len(yc_c)))
    _, cuped_p = stats.ttest_ind(yc_t, yc_c, equal_var=False)

    var_raw = float(np.var(y, ddof=1))
    var_cuped = float(np.var(y_cuped, ddof=1))
    vr_pct = max(0.0, (1.0 - var_cuped / max(var_raw, 1e-12)) * 100.0)

    return {
        "theta": round(theta, 4),
        "variance_reduction_pct": round(vr_pct, 2),
        "raw_diff_eur": round(raw_diff, 3),
        "raw_se_eur": round(raw_se, 4),
        "raw_ci_low_eur": round(raw_diff - 1.96 * raw_se, 3),
        "raw_ci_high_eur": round(raw_diff + 1.96 * raw_se, 3),
        "raw_p_value": round(float(raw_p), 6),
        "cuped_diff_eur": round(cuped_diff, 3),
        "cuped_se_eur": round(cuped_se, 4),
        "cuped_ci_low_eur": round(cuped_diff - 1.96 * cuped_se, 3),
        "cuped_ci_high_eur": round(cuped_diff + 1.96 * cuped_se, 3),
        "cuped_p_value": round(float(cuped_p), 6),
    }


def generate_experiment_data(out_csv: Path, seed: int = 42, n_users: int = 28000) -> pd.DataFrame:
    """Generate realistic 14-day e-commerce checkout A/B experiment with pre-experiment covariate."""
    rng = np.random.default_rng(seed)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    user_ids = np.arange(1, n_users + 1)
    variants = rng.choice(["control", "treatment"], size=n_users, p=[0.5, 0.5])
    devices = rng.choice(["Mobile", "Desktop"], size=n_users, p=[0.62, 0.38])
    user_types = rng.choice(["New", "Returning"], size=n_users, p=[0.58, 0.42])
    experiment_day = rng.integers(1, 15, size=n_users)

    # Pre-experiment covariates (drawn strictly BEFORE treatment effect -> zero leakage!)
    pre_mean = np.where(user_types == "Returning", 4.8, 1.9)
    pre_exp_sessions = np.round(np.clip(rng.gamma(shape=2.2, scale=pre_mean / 2.2), 0.1, 20.0), 2)
    latent_propensity = rng.binomial(1, np.clip(0.03 + 0.015 * pre_exp_sessions + np.where(user_types == "Returning", 0.04, 0.0), 0.01, 0.45))
    pre_spend_base = np.where(latent_propensity == 1, rng.lognormal(np.log(75.0), 0.40), 0.0)
    pre_exp_spend_eur = np.round(np.clip(pre_spend_base + rng.normal(0.0, 10.0, size=n_users), 0.0, 500.0), 2)

    # Conversion probability correlated with pre-experiment propensity, device & user_type
    base_p = np.where(devices == "Desktop", 0.032, 0.018) + 0.36 * latent_propensity

    # Mild novelty bump in days 1–3 that stabilizes (still strongly positive in Week 2!)
    novelty_mult = np.where(experiment_day <= 3, 1.12, 1.00)
    lift = np.where(variants == "treatment", np.where(devices == "Mobile", 0.0125, 0.0038) * novelty_mult, 0.0)
    lift = np.where((variants == "treatment") & (user_types == "New"), lift * 1.15, lift * 0.92)
    conv_prob = np.clip(base_p + lift, 0.005, 0.65)
    converted = rng.binomial(1, conv_prob)

    # Order value (correlated with pre-experiment spend propensity for high-signal unbiased CUPED)
    aov_mu = np.where(devices == "Desktop", np.log(80.0), np.log(70.0)) + 0.08 * np.log1p(pre_exp_sessions)
    order_value = np.where(converted == 1, np.round(0.45 * pre_spend_base + 0.55 * rng.lognormal(aov_mu, 0.35), 2), 0.0)

    # Guardrail metrics (no practical degradation)
    err_p = np.where(variants == "treatment", 0.0112, 0.0110)
    checkout_error = rng.binomial(1, err_p)
    latency_ms = np.round(
        np.clip(
            rng.normal(np.where(variants == "treatment", 418.0, 412.0), 68.0),
            180.0,
            1200.0,
        ),
        1,
    )
    refund_p = np.where(converted == 1, np.where(variants == "treatment", 0.0285, 0.0280), 0.0)
    refunded = rng.binomial(1, refund_p)

    df = pd.DataFrame({
        "user_id": user_ids,
        "experiment_day": experiment_day,
        "variant": variants,
        "device": devices,
        "user_type": user_types,
        "pre_exp_sessions": pre_exp_sessions,
        "pre_exp_spend_eur": pre_exp_spend_eur,
        "converted": converted,
        "order_value_eur": order_value,
        "checkout_error": checkout_error,
        "latency_ms": latency_ms,
        "refunded": refunded,
    })
    df.to_csv(out_csv, index=False)
    return df


def _render_forest_svg(overall: dict, segments: list[dict], out_path: Path) -> None:
    w, h = 820, 340
    pad_l, pad_r, pad_t, pad_b = 185, 115, 52, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    rows = [{"label": "GLOBAL (Todos)", "abs_lift_pp": overall["abs_lift_pp"], "ci_low_pp": overall["ci_low_pp"], "ci_high_pp": overall["ci_high_pp"], "sig": overall["p_value"] < 0.05, "is_overall": True}]
    for s in segments:
        rows.append({
            "label": f'{s["dimension"]}: {s["segment"]}',
            "abs_lift_pp": s["abs_lift_pp"],
            "ci_low_pp": s["ci_low_pp"],
            "ci_high_pp": s["ci_high_pp"],
            "sig": s["p_holm"] < 0.05,
            "is_overall": False,
        })

    min_x = min(-0.5, min(r["ci_low_pp"] for r in rows) - 0.25)
    max_x = max(1.8, max(r["ci_high_pp"] for r in rows) + 0.25)

    def sx(val: float) -> float:
        return pad_l + (val - min_x) / (max_x - min_x) * plot_w

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="Forest plot del lift de conversión e intervalos de confianza 95%">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="28" y="28" fill="#0f172a" font-family="Inter,-apple-system,sans-serif" font-size="14" font-weight="700">Lift de Conversión (pp) e IC 95% — Global y Segmentos (Holm-Bonferroni)</text>',
    ]
    zx = sx(0.0)
    for tick in np.linspace(round(min_x, 1), round(max_x, 1), 6):
        tx = sx(float(tick))
        parts.append(f'<line x1="{tx:.1f}" y1="{pad_t}" x2="{tx:.1f}" y2="{pad_t + plot_h}" stroke="#eef2f6" stroke-width="1"/>')
        parts.append(f'<text x="{tx:.1f}" y="{h - 22}" text-anchor="middle" fill="#64748b" font-family="monospace" font-size="10">{tick:+.2f} pp</text>')
    parts.append(f'<line x1="{zx:.1f}" y1="{pad_t - 4}" x2="{zx:.1f}" y2="{pad_t + plot_h + 4}" stroke="#64748b" stroke-width="1.5" stroke-dasharray="4,3"/>')

    slot = plot_h / len(rows)
    for idx, r in enumerate(rows):
        cy = pad_t + idx * slot + slot / 2
        col = "#0f172a" if r["is_overall"] else ("#0f766e" if r["sig"] else "#64748b")
        fw = "700" if r["is_overall"] else "500"
        if r["is_overall"]:
            parts.append(f'<rect x="20" y="{cy - slot*0.42:.1f}" width="{w - 40}" height="{slot*0.84:.1f}" rx="3" fill="#f8fafc"/>')
        parts.append(f'<text x="{pad_l - 14}" y="{cy + 4:.1f}" text-anchor="end" fill="#0f172a" font-family="Inter,sans-serif" font-size="12" font-weight="{fw}">{html.escape(r["label"])}</text>')
        parts.append(f'<line x1="{sx(r["ci_low_pp"]):.1f}" y1="{cy:.1f}" x2="{sx(r["ci_high_pp"]):.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="2.6"/>')
        parts.append(f'<circle cx="{sx(r["abs_lift_pp"]):.1f}" cy="{cy:.1f}" r="{"6" if r["is_overall"] else "5"}" fill="{col}"/>')
        badge = "*" if r["sig"] else ""
        parts.append(f'<text x="{w - pad_r + 12}" y="{cy + 4:.1f}" fill="{col}" font-family="monospace" font-size="11" font-weight="600">{r["abs_lift_pp"]:+.2f} pp{badge}</text>')

    parts.append(f'<text x="{pad_l}" y="{h - 5}" fill="#64748b" font-family="Inter,sans-serif" font-size="9.5">* p ajustado (Holm-Bonferroni) &lt; 0.05  |  Línea discontinua = efecto nulo (0 pp)</text>')
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def _render_bootstrap_svg(boot_samples_pp: np.ndarray, bayes_prob: float, ci_low: float, ci_high: float, out_path: Path) -> None:
    w, h = 820, 310
    pad_l, pad_r, pad_t, pad_b = 58, 32, 52, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    counts, edges = np.histogram(boot_samples_pp, bins=32)
    max_c = int(counts.max()) if len(counts) else 1
    x_min, x_max = float(edges[0]), float(edges[-1])

    def sx(v: float) -> float:
        return pad_l + (v - x_min) / max(x_max - x_min, 1e-6) * plot_w

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="Distribución bootstrap del lift de conversión">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="58" y="28" fill="#0f172a" font-family="Inter,-apple-system,sans-serif" font-size="14" font-weight="700">Distribución Bootstrap del Lift (4.000 réplicas) · P(B &gt; A) = {bayes_prob*100:.1f}%</text>',
    ]
    for i in range(len(counts)):
        x0 = sx(float(edges[i]))
        x1 = sx(float(edges[i + 1]))
        mid = 0.5 * (edges[i] + edges[i + 1])
        bh = (int(counts[i]) / max_c) * plot_h
        in_ci = ci_low <= mid <= ci_high
        col = "#1e3a5f" if (mid > 0 and in_ci) else ("#94a3b8" if in_ci else "#cbd5e1")
        parts.append(f'<rect x="{x0:.1f}" y="{pad_t + plot_h - bh:.1f}" width="{max(1.5, x1 - x0 - 1):.1f}" height="{bh:.1f}" fill="{col}" fill-opacity="0.86"/>')

    if x_min <= 0 <= x_max:
        zx = sx(0.0)
        parts.append(f'<line x1="{zx:.1f}" y1="{pad_t}" x2="{zx:.1f}" y2="{pad_t + plot_h}" stroke="#dc2626" stroke-width="2" stroke-dasharray="4,3"/>')
        parts.append(f'<text x="{zx + 4:.1f}" y="{pad_t + 12}" fill="#dc2626" font-family="monospace" font-size="10">0 pp</text>')

    for tick in np.linspace(x_min, x_max, 6):
        tx = sx(float(tick))
        parts.append(f'<text x="{tx:.1f}" y="{h - 22}" text-anchor="middle" fill="#64748b" font-family="monospace" font-size="10">{tick:+.2f}</text>')
    parts.append(f'<text x="{pad_l + plot_w/2:.1f}" y="{h - 5}" text-anchor="middle" fill="#475569" font-family="Inter,sans-serif" font-size="10">Lift absoluto (puntos porcentuales) · IC 95% bootstrap: [{ci_low:+.2f}, {ci_high:+.2f}] pp</text>')
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def _render_power_curve_svg(baseline_cr: float, current_n_per_arm: int, out_path: Path) -> None:
    w, h = 820, 310
    pad_l, pad_r, pad_t, pad_b = 76, 34, 52, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    mdes = np.linspace(0.06, 0.28, 25)
    n80 = [required_sample_size_per_arm(baseline_cr, float(m), 0.05, 0.80) for m in mdes]
    n90 = [required_sample_size_per_arm(baseline_cr, float(m), 0.05, 0.90) for m in mdes]
    max_n = max(max(n90), current_n_per_arm) * 1.1

    def sx(m: float) -> float:
        return pad_l + (m - mdes[0]) / (mdes[-1] - mdes[0]) * plot_w

    def sy(n: float) -> float:
        return pad_t + plot_h - min(n, max_n) / max_n * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="Curva de potencia estadística y tamaño muestral">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="76" y="28" fill="#0f172a" font-family="Inter,-apple-system,sans-serif" font-size="14" font-weight="700">Tamaño Muestral por Variante vs. MDE Relativo (alfa = 5%)</text>',
    ]
    for i in range(5):
        y = pad_t + plot_h * (1 - i / 4)
        val = max_n * i / 4
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#eef2f6" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#64748b" font-family="monospace" font-size="10">{val/1000:.0f}k</text>')
    for m in [0.06, 0.10, 0.14, 0.18, 0.22, 0.26]:
        parts.append(f'<text x="{sx(m):.1f}" y="{h - 22}" text-anchor="middle" fill="#64748b" font-family="monospace" font-size="10">{m*100:.0f}%</text>')

    pts80 = " ".join(f"{sx(float(m)):.1f},{sy(n):.1f}" for m, n in zip(mdes, n80))
    pts90 = " ".join(f"{sx(float(m)):.1f},{sy(n):.1f}" for m, n in zip(mdes, n90))
    parts.append(f'<polyline fill="none" stroke="#0f172a" stroke-width="2.4" points="{pts80}"/>')
    parts.append(f'<polyline fill="none" stroke="#0f766e" stroke-width="2.2" stroke-dasharray="5,3" points="{pts90}"/>')

    cy_cur = sy(current_n_per_arm)
    parts.append(f'<line x1="{pad_l}" y1="{cy_cur:.1f}" x2="{w - pad_r}" y2="{cy_cur:.1f}" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="3,3"/>')
    parts.append(f'<text x="{w - pad_r - 4}" y="{cy_cur - 6:.1f}" text-anchor="end" fill="#dc2626" font-family="monospace" font-size="10">N actual/rama = {current_n_per_arm:,}</text>')

    parts.append('<line x1="560" y1="22" x2="582" y2="22" stroke="#0f172a" stroke-width="2.4"/><text x="588" y="25" fill="#334155" font-family="Inter,sans-serif" font-size="10.5">Potencia 80%</text>')
    parts.append('<line x1="670" y1="22" x2="692" y2="22" stroke="#0f766e" stroke-width="2.2" stroke-dasharray="5,3"/><text x="698" y="25" fill="#334155" font-family="Inter,sans-serif" font-size="10.5">Potencia 90%</text>')
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def _render_daily_trajectory_svg(trajectory: list[dict], out_path: Path) -> None:
    w, h = 820, 310
    pad_l, pad_r, pad_t, pad_b = 68, 36, 52, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    all_y = [r["ci_low_pp"] for r in trajectory] + [r["ci_high_pp"] for r in trajectory] + [0.0]
    y_min = min(all_y) - 0.3
    y_max = max(all_y) + 0.3
    n = len(trajectory)

    def sx(day: int) -> float:
        return pad_l + (day - 1) / max(n - 1, 1) * plot_w

    def sy(val: float) -> float:
        return pad_t + plot_h - (val - y_min) / max(y_max - y_min, 1e-6) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="Trayectoria acumulada diaria del lift de conversión">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="68" y="28" fill="#0f172a" font-family="Inter,-apple-system,sans-serif" font-size="14" font-weight="700">Trayectoria Acumulada (Días 1–14) — Lift de Conversión e IC 95% (Novelty Check)</text>',
    ]
    for tick in np.linspace(y_min, y_max, 5):
        yy = sy(float(tick))
        parts.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" stroke="#eef2f6" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#64748b" font-family="monospace" font-size="10">{tick:+.1f}</text>')

    zy = sy(0.0)
    parts.append(f'<line x1="{pad_l}" y1="{zy:.1f}" x2="{w - pad_r}" y2="{zy:.1f}" stroke="#dc2626" stroke-width="1.3" stroke-dasharray="4,3"/>')

    # Week 1 vs Week 2 divider
    wx = sx(7.5)
    parts.append(f'<line x1="{wx:.1f}" y1="{pad_t}" x2="{wx:.1f}" y2="{pad_t + plot_h}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="3,3"/>')
    parts.append(f'<text x="{wx - 8:.1f}" y="{pad_t + 14}" text-anchor="end" fill="#64748b" font-family="Inter,sans-serif" font-size="9.5">Semana 1</text>')
    parts.append(f'<text x="{wx + 8:.1f}" y="{pad_t + 14}" text-anchor="start" fill="#64748b" font-family="Inter,sans-serif" font-size="9.5">Semana 2</text>')

    # Shaded 95% CI polygon
    upper = [f"{sx(r['day']):.1f},{sy(r['ci_high_pp']):.1f}" for r in trajectory]
    lower = [f"{sx(r['day']):.1f},{sy(r['ci_low_pp']):.1f}" for r in reversed(trajectory)]
    parts.append(f'<polygon points="{" ".join(upper + lower)}" fill="#0f766e" fill-opacity="0.14"/>')

    line_pts = " ".join(f"{sx(r['day']):.1f},{sy(r['cum_lift_pp']):.1f}" for r in trajectory)
    parts.append(f'<polyline fill="none" stroke="#0f172a" stroke-width="2.4" points="{line_pts}"/>')
    for r in trajectory:
        cx, cy = sx(r["day"]), sy(r["cum_lift_pp"])
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.5" fill="#0f172a"/>')
        parts.append(f'<text x="{cx:.1f}" y="{h - 22}" text-anchor="middle" fill="#64748b" font-family="monospace" font-size="9.5">D{r["day"]}</text>')

    parts.append(f'<text x="{pad_l + plot_w/2:.1f}" y="{h - 5}" text-anchor="middle" fill="#475569" font-family="Inter,sans-serif" font-size="10">Día del experimento · Banda sombreada = IC 95% acumulado</text>')
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def _build_demo_html(results: dict, out_path: Path) -> None:
    p = results["primary_conversion"]
    srm = results["srm"]
    rev = results["revenue_impact"]
    cuped = results["cuped_rpv"]
    nov = results["novelty_check"]
    verdict = results["verdict"]

    seg_rows = "\n".join(
        f'<tr><td><strong>{html.escape(s["dimension"])}</strong></td>'
        f'<td>{html.escape(s["segment"])}</td>'
        f'<td class="num">{s["n_control"] + s["n_treatment"]:,}</td>'
        f'<td class="num">{s["control_rate"]*100:.2f}%</td>'
        f'<td class="num">{s["treatment_rate"]*100:.2f}%</td>'
        f'<td class="num">{s["abs_lift_pp"]:+.2f} pp</td>'
        f'<td class="num">[{s["ci_low_pp"]:+.2f}, {s["ci_high_pp"]:+.2f}]</td>'
        f'<td class="num">{_fmt_p(s["p_value"])}</td>'
        f'<td class="num">{_fmt_p(s["p_holm"])}</td>'
        f'<td><span class="badge {"badge-ok" if s["p_holm"] < 0.05 else "badge-neu"}">{"Sig." if s["p_holm"] < 0.05 else "No sig."}</span></td></tr>'
        for s in results["segments"]
    )
    guard_rows = "\n".join(
        f'<tr><td><strong>{html.escape(g["metric"])}</strong></td>'
        f'<td class="num">{html.escape(g["control_fmt"])}</td>'
        f'<td class="num">{html.escape(g["treatment_fmt"])}</td>'
        f'<td class="num">{html.escape(g["threshold"])}</td>'
        f'<td class="num">{_fmt_p(g["p_value"])}</td>'
        f'<td><span class="badge {"badge-ok" if g["status"] == "PASS" else "badge-fail"}">{html.escape(g["status"])}</span></td></tr>'
        for g in results["guardrails"]
    )
    v_cls = "badge-ok" if verdict == "SHIP" else ("badge-warn" if verdict == "ITERATE" else "badge-fail")
    nov_cls = "badge-ok" if nov["status"] == "STABLE" else "badge-warn"

    html_doc = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>A/B Testing &amp; Experimentación de Producto — Manuel Verdejo</title>
<style>
  :root {{ --bg:#f8fafc; --surface:#fff; --surface-alt:#f8fafc; --border:#e2e8f0; --row-border:#eef2f6; --text:#0f172a; --muted:#475569; --soft:#64748b; --ok:#15803d; --ok-bg:#dcfce7; --warn:#b45309; --warn-bg:#fef3c7; --bad:#b91c1c; --bad-bg:#fee2e2; --neu-bg:#f1f5f9; --btn-dark:#0f172a; --btn-dark-txt:#fff; }}
  [data-theme="dark"] {{ --bg:#0b1120; --surface:#162033; --surface-alt:#0f172a; --border:#263449; --row-border:#1d283b; --text:#f8fafc; --muted:#cbd5e1; --soft:#94a3b8; --ok:#86efac; --ok-bg:rgba(22,163,74,0.2); --warn:#fde68a; --warn-bg:rgba(217,119,6,0.22); --bad:#fca5a5; --bad-bg:rgba(220,38,38,0.2); --neu-bg:#1e293b; --btn-dark:#f8fafc; --btn-dark-txt:#0f172a; }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{ font-family:Inter,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.55; padding:2rem 1rem 3rem; transition:background .2s,color .2s; }}
  .wrap {{ max-width:1080px; margin:0 auto; }}
  .topbar {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:1rem; padding-bottom:1.25rem; border-bottom:1px solid var(--border); margin-bottom:1.75rem; }}
  .actions {{ display:flex; flex-wrap:wrap; gap:0.45rem; align-items:center; }}
  h1 {{ font-size:1.55rem; letter-spacing:-0.02em; }}
  .sub {{ color:var(--muted); font-size:0.92rem; margin-top:0.25rem; }}
  .btn {{ appearance:none; display:inline-block; padding:0.48rem 0.9rem; border:1px solid var(--border); background:var(--surface); color:var(--text); border-radius:4px; text-decoration:none; font-size:0.82rem; font-weight:600; cursor:pointer; font-family:inherit; }}
  .btn:hover {{ background:var(--surface-alt); border-color:var(--soft); }}
  .btn-dark {{ background:var(--btn-dark); color:var(--btn-dark-txt); border-color:var(--btn-dark); }}
  .btn-sm {{ padding:0.32rem 0.65rem; font-size:0.76rem; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(168px,1fr)); gap:0.9rem; margin-bottom:1.5rem; }}
  .kpi {{ background:var(--surface); border:1px solid var(--border); border-radius:4px; padding:1rem 1.05rem; }}
  .kpi-label {{ font-size:0.73rem; text-transform:uppercase; letter-spacing:0.04em; color:var(--soft); font-weight:600; }}
  .kpi-val {{ font-size:1.38rem; font-weight:700; margin-top:0.2rem; }}
  .kpi-note {{ font-size:0.77rem; color:var(--muted); margin-top:0.15rem; }}
  .card {{ background:var(--surface); border:1px solid var(--border); border-radius:4px; padding:1.25rem; margin-bottom:1.25rem; }}
  .card h2 {{ font-size:1.05rem; margin-bottom:0.75rem; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:1.25rem; }}
  img.fig {{ width:100%; height:auto; display:block; border:1px solid var(--border); border-radius:4px; background:#fff; padding:4px; }}
  [data-theme="dark"] img.fig {{ background:#e9eef5; filter:brightness(0.95) contrast(1.03); }}
  .table-wrap {{ width:100%; overflow-x:auto; -webkit-overflow-scrolling:touch; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.82rem; }}
  th, td {{ padding:0.52rem 0.55rem; border-bottom:1px solid var(--row-border); text-align:left; }}
  th {{ color:var(--soft); font-weight:600; font-size:0.75rem; background:var(--surface-alt); }}
  td.num, th.num {{ text-align:right; font-family:ui-monospace,Consolas,monospace; }}
  .badge {{ display:inline-block; padding:0.14rem 0.5rem; border-radius:4px; font-size:0.74rem; font-weight:700; }}
  .badge-ok {{ color:var(--ok); background:var(--ok-bg); }}
  .badge-warn {{ color:var(--warn); background:var(--warn-bg); }}
  .badge-fail {{ color:var(--bad); background:var(--bad-bg); }}
  .badge-neu {{ color:var(--muted); background:var(--neu-bg); }}
  .calc-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:0.65rem; margin-bottom:0.8rem; }}
  .presets {{ display:flex; flex-wrap:wrap; gap:0.4rem; margin-bottom:0.85rem; }}
  label {{ display:block; font-size:0.75rem; color:var(--soft); font-weight:600; margin-bottom:0.2rem; }}
  input {{ width:100%; padding:0.42rem 0.55rem; border:1px solid var(--border); background:var(--surface-alt); color:var(--text); border-radius:4px; font-family:ui-monospace,Consolas,monospace; font-size:0.86rem; }}
  .calc-out {{ background:var(--surface-alt); border:1px solid var(--border); border-radius:4px; padding:0.85rem 1rem; font-size:0.85rem; color:var(--text); }}
  .verdict-box {{ border-left:4px solid #15803d; background:var(--surface-alt); padding:0.9rem 1.1rem; border-radius:0 4px 4px 0; font-size:0.9rem; color:var(--muted); }}
  @media (max-width:860px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div>
      <h1>A/B Testing &amp; Experimentación — Rediseño de Checkout</h1>
      <p class="sub">N = {results["total_users"]:,} (14 días) · SRM, z-test, Bootstrap (4.000), Bayes, CUPED, Novelty Check y Holm-Bonferroni.</p>
    </div>
    <div class="actions">
      <button type="button" class="btn" id="theme-btn">Tema oscuro</button>
      <a class="btn" href="../../index.html#proyectos">&larr; Portafolio</a>
      <a class="btn" href="README.md">README</a>
    </div>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="kpi-label">Veredicto</div><div class="kpi-val"><span class="badge {v_cls}" style="font-size:1rem;">{html.escape(verdict)}</span></div><div class="kpi-note">{html.escape(results["verdict_reason"])}</div></div>
    <div class="kpi"><div class="kpi-label">Lift Conversión</div><div class="kpi-val">{p["abs_lift_pp"]:+.2f} pp</div><div class="kpi-note">{p["rel_lift_pct"]:+.1f}% relativo (p {_fmt_p(p["p_value"])})</div></div>
    <div class="kpi"><div class="kpi-label">CUPED (RPV)</div><div class="kpi-val">-{cuped["variance_reduction_pct"]:.1f}% var.</div><div class="kpi-note">SE €{cuped["raw_se_eur"]:.3f} &rarr; €{cuped["cuped_se_eur"]:.3f}</div></div>
    <div class="kpi"><div class="kpi-label">Novelty Check</div><div class="kpi-val"><span class="badge {nov_cls}">{html.escape(nov["status"])}</span></div><div class="kpi-note">S1 {nov["week1_lift_pp"]:+.2f} vs S2 {nov["week2_lift_pp"]:+.2f} pp</div></div>
    <div class="kpi"><div class="kpi-label">Control SRM</div><div class="kpi-val">{'FAIL' if srm["srm_detected"] else 'PASS'}</div><div class="kpi-note">{srm["control_share_pct"]:.2f}% / {srm["treatment_share_pct"]:.2f}% (p={srm["p_value"]:.3f})</div></div>
    <div class="kpi"><div class="kpi-label">Impacto Anual Est.</div><div class="kpi-val">&euro;{rev["annual_incremental_eur"]:,.0f}</div><div class="kpi-note">IC 95%: &euro;{rev["annual_ci_low_eur"]:,.0f} a &euro;{rev["annual_ci_high_eur"]:,.0f}</div></div>
  </div>

  <div class="card">
    <div class="verdict-box"><strong>Decisión ejecutiva ({html.escape(verdict)}):</strong> desplegar el checkout simplificado en 1 página al 100% de tráfico <strong>Mobile</strong> primero (lift más alto y significativo tras Holm-Bonferroni) y mantener monitorización de latencia/errores 14 días. La semana 2 mantiene el efecto (<strong>{nov["week2_lift_pp"]:+.2f} pp</strong> frente a <strong>{nov["week1_lift_pp"]:+.2f} pp</strong> en semana 1), descartando efecto novedad pasajero.</div>
  </div>

  <div class="card">
    <h2>Resultados estadísticos y trayectoria temporal</h2>
    <div class="grid2">
      <img class="fig" src="figures/ab_lift_ci.svg" alt="Forest plot de conversión">
      <img class="fig" src="figures/daily_trajectory.svg" alt="Trayectoria acumulada diaria">
    </div>
    <div class="grid2" style="margin-top:1rem;">
      <img class="fig" src="figures/bootstrap_posterior.svg" alt="Distribución bootstrap">
      <img class="fig" src="figures/power_mde_curve.svg" alt="Curva de potencia y MDE">
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <h2>Reducción de varianza CUPED (Revenue / Visitor)</h2>
      <div class="table-wrap"><table>
        <thead><tr><th>Estimador</th><th class="num">Dif. EUR</th><th class="num">SE EUR</th><th class="num">IC 95%</th><th class="num">p-valor</th></tr></thead>
        <tbody>
          <tr><td>Sin ajustar (Raw)</td><td class="num">&euro;{cuped["raw_diff_eur"]:+.3f}</td><td class="num">&euro;{cuped["raw_se_eur"]:.4f}</td><td class="num">[&euro;{cuped["raw_ci_low_eur"]:+.2f}, &euro;{cuped["raw_ci_high_eur"]:+.2f}]</td><td class="num">{_fmt_p(cuped["raw_p_value"])}</td></tr>
          <tr><td><strong>CUPED (&theta;={cuped["theta"]:.3f})</strong></td><td class="num"><strong>&euro;{cuped["cuped_diff_eur"]:+.3f}</strong></td><td class="num"><strong>&euro;{cuped["cuped_se_eur"]:.4f}</strong></td><td class="num">[&euro;{cuped["cuped_ci_low_eur"]:+.2f}, &euro;{cuped["cuped_ci_high_eur"]:+.2f}]</td><td class="num">{_fmt_p(cuped["cuped_p_value"])}</td></tr>
        </tbody>
      </table></div>
      <p class="kpi-note" style="margin-top:0.65rem;">Covariable pre-experimento: gasto previo 90d (<code>pre_exp_spend_eur</code>, independiente del tratamiento). Reducción de varianza lograda: <strong>{cuped["variance_reduction_pct"]:.1f}%</strong>, permitiendo detectar efectos más pequeños con la misma muestra.</p>
    </div>

    <div class="card">
      <h2>Estabilidad Semana 1 vs Semana 2 (Novelty Check)</h2>
      <div class="table-wrap"><table>
        <thead><tr><th>Ventana</th><th class="num">CR A</th><th class="num">CR B</th><th class="num">Lift (pp)</th><th class="num">p-valor</th></tr></thead>
        <tbody>
          <tr><td><strong>Semana 1 (D1–D7)</strong></td><td class="num">{nov["week1_control_rate"]*100:.2f}%</td><td class="num">{nov["week1_treatment_rate"]*100:.2f}%</td><td class="num">{nov["week1_lift_pp"]:+.2f} pp</td><td class="num">{_fmt_p(nov["week1_p"])}</td></tr>
          <tr><td><strong>Semana 2 (D8–D14)</strong></td><td class="num">{nov["week2_control_rate"]*100:.2f}%</td><td class="num">{nov["week2_treatment_rate"]*100:.2f}%</td><td class="num">{nov["week2_lift_pp"]:+.2f} pp</td><td class="num">{_fmt_p(nov["week2_p"])}</td></tr>
        </tbody>
      </table></div>
      <p class="kpi-note" style="margin-top:0.65rem;">Estado: <span class="badge {nov_cls}">{html.escape(nov["status"])}</span> — {html.escape(nov["note"])}</p>
    </div>
  </div>

  <div class="card">
    <h2>Segmentación con corrección Holm-Bonferroni</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>Dimensión</th><th>Segmento</th><th class="num">N</th><th class="num">CR A</th><th class="num">CR B</th><th class="num">Lift</th><th class="num">IC 95%</th><th class="num">p bruto</th><th class="num">p Holm</th><th>Estado</th></tr></thead>
      <tbody>{seg_rows}</tbody>
    </table></div>
  </div>

  <div class="grid2">
    <div class="card">
      <h2>Métricas Secundarias y Guardrails</h2>
      <div class="table-wrap"><table>
        <thead><tr><th>Métrica</th><th class="num">Control</th><th class="num">Tratamiento</th><th class="num">Umbral práctico</th><th class="num">p</th><th>Estado</th></tr></thead>
        <tbody>{guard_rows}</tbody>
      </table></div>
    </div>

    <div class="card">
      <h2>Calculadora Interactiva A/B &amp; Potencia</h2>
      <div class="presets">
        <button type="button" class="btn btn-sm" id="preset-ship">Este experimento (SHIP)</button>
        <button type="button" class="btn btn-sm" id="preset-srm">SRM roto (53/47)</button>
        <button type="button" class="btn btn-sm" id="preset-hold">Submuestreado (HOLD)</button>
      </div>
      <div class="calc-grid">
        <div><label for="c-n">Visitas Control (A)</label><input id="c-n" type="number" value="{srm["n_control"]}" min="10"></div>
        <div><label for="c-x">Conv. Control (A)</label><input id="c-x" type="number" value="{results["conversions_control"]}" min="0"></div>
        <div><label for="t-n">Visitas Trat. (B)</label><input id="t-n" type="number" value="{srm["n_treatment"]}" min="10"></div>
        <div><label for="t-x">Conv. Trat. (B)</label><input id="t-x" type="number" value="{results["conversions_treatment"]}" min="0"></div>
      </div>
      <div class="calc-grid">
        <div><label for="mde">MDE relativo (%)</label><input id="mde" type="number" value="12" min="1" max="80"></div>
        <div><label for="alpha">Alfa (%)</label><input id="alpha" type="number" value="5" min="1" max="20"></div>
        <div style="display:flex;align-items:flex-end;"><button type="button" class="btn btn-dark" id="calc-btn" style="width:100%;">Calcular</button></div>
      </div>
      <div class="calc-out" id="calc-out"></div>
    </div>
  </div>
</div>
<script>
(function () {{
  var themeBtn = document.getElementById('theme-btn');
  function applyTheme(t) {{
    document.documentElement.setAttribute('data-theme', t);
    themeBtn.textContent = t === 'dark' ? 'Tema claro' : 'Tema oscuro';
  }}
  applyTheme(localStorage.getItem('theme') || 'light');
  themeBtn.addEventListener('click', function () {{
    var next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    localStorage.setItem('theme', next);
    applyTheme(next);
  }});

  function normCdf(x) {{
    var t = 1 / (1 + 0.2316419 * Math.abs(x));
    var d = 0.3989423 * Math.exp(-x * x / 2);
    var p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
    return x > 0 ? 1 - p : p;
  }}
  function calc() {{
    var nc = Math.max(1, parseInt(document.getElementById('c-n').value, 10) || 1);
    var xc = Math.min(nc, Math.max(0, parseInt(document.getElementById('c-x').value, 10) || 0));
    var nt = Math.max(1, parseInt(document.getElementById('t-n').value, 10) || 1);
    var xt = Math.min(nt, Math.max(0, parseInt(document.getElementById('t-x').value, 10) || 0));
    var mde = Math.max(0.01, (parseFloat(document.getElementById('mde').value) || 10) / 100);
    var alpha = Math.min(0.25, Math.max(0.005, (parseFloat(document.getElementById('alpha').value) || 5) / 100));

    var pc = xc / nc, pt = xt / nt;
    var diff = pt - pc;
    var pool = (xc + xt) / (nc + nt);
    var sePool = Math.sqrt(Math.max(pool * (1 - pool) * (1 / nc + 1 / nt), 1e-12));
    var z = diff / sePool;
    var pval = 2 * (1 - normCdf(Math.abs(z)));
    var seUn = Math.sqrt(Math.max(pc * (1 - pc) / nc + pt * (1 - pt) / nt, 1e-12));
    var zCrit = alpha <= 0.01 ? 2.576 : (alpha <= 0.05 ? 1.96 : 1.645);
    var lo = (diff - zCrit * seUn) * 100, hi = (diff + zCrit * seUn) * 100;

    var p2 = Math.min(0.99, Math.max(0.001, pc * (1 + mde)));
    var pb = 0.5 * (pc + p2);
    var nReq = Math.ceil(Math.pow(zCrit * Math.sqrt(2 * pb * (1 - pb)) + 0.8416 * Math.sqrt(pc * (1 - pc) + p2 * (1 - p2)), 2) / Math.pow(p2 - pc, 2));

    var tot = nc + nt;
    var chi2 = Math.pow(nc - tot / 2, 2) / (tot / 2) + Math.pow(nt - tot / 2, 2) / (tot / 2);
    var srmBad = chi2 > 6.635;

    var decision = srmBad ? 'STOP (SRM detectado)' : (pval < alpha && diff > 0 ? 'SHIP (significativo +)' : 'HOLD / ITERATE');
    var pStr = pval < 0.0001 ? '< 0.0001' : pval.toFixed(4);
    document.getElementById('calc-out').innerHTML =
      '<strong>CR A:</strong> ' + (pc * 100).toFixed(2) + '% &nbsp;|&nbsp; <strong>CR B:</strong> ' + (pt * 100).toFixed(2) + '%<br>' +
      '<strong>Lift:</strong> ' + (diff * 100 >= 0 ? '+' : '') + (diff * 100).toFixed(2) + ' pp &nbsp;|&nbsp; <strong>IC:</strong> [' + lo.toFixed(2) + ', ' + hi.toFixed(2) + '] pp<br>' +
      '<strong>z:</strong> ' + z.toFixed(2) + ' &nbsp;|&nbsp; <strong>p-valor:</strong> ' + pStr + ' &nbsp;|&nbsp; <strong>N req/rama (80%):</strong> ' + nReq.toLocaleString('es-ES') + '<br>' +
      '<strong>SRM chi2:</strong> ' + chi2.toFixed(2) + ' (' + (srmBad ? 'ALERTA' : 'OK') + ') &nbsp;|&nbsp; <strong>Veredicto:</strong> ' + decision;
  }}
  function setPreset(cn, cx, tn, tx) {{
    document.getElementById('c-n').value = cn;
    document.getElementById('c-x').value = cx;
    document.getElementById('t-n').value = tn;
    document.getElementById('t-x').value = tx;
    calc();
  }}
  document.getElementById('preset-ship').addEventListener('click', function () {{ setPreset({srm["n_control"]}, {results["conversions_control"]}, {srm["n_treatment"]}, {results["conversions_treatment"]}); }});
  document.getElementById('preset-srm').addEventListener('click', function () {{ setPreset(5300, 290, 4700, 320); }});
  document.getElementById('preset-hold').addEventListener('click', function () {{ setPreset(2200, 120, 2200, 134); }});
  document.getElementById('calc-btn').addEventListener('click', calc);
  ['c-n', 'c-x', 't-n', 't-x', 'mde', 'alpha'].forEach(function (id) {{
    document.getElementById(id).addEventListener('input', calc);
  }});
  calc();
}})();
</script>
</body>
</html>
"""
    out_path.write_text(html_doc, encoding="utf-8")


def run_analysis(
    data_csv: Path | None = None,
    output_dir: Path = OUTPUT_DIR,
    figures_dir: Path = FIGURES_DIR,
    demo_path: Path | None = None,
    seed: int = 42,
    n_bootstrap: int = 4000,
    regenerate: bool = False,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    if data_csv is None:
        data_csv = DATA_DIR / "ab_checkout_experiment.csv"
    if demo_path is None:
        demo_path = BASE_DIR / "demo.html"

    required_cols = {"experiment_day", "pre_exp_sessions", "pre_exp_spend_eur"}
    if regenerate or not data_csv.exists():
        df = generate_experiment_data(data_csv, seed=seed)
    else:
        df = pd.read_csv(data_csv)
        if not required_cols.issubset(set(df.columns)):
            df = generate_experiment_data(data_csv, seed=seed)

    ctrl = df[df["variant"] == "control"]
    trt = df[df["variant"] == "treatment"]
    c_n, t_n = int(len(ctrl)), int(len(trt))
    c_x, t_x = int(ctrl["converted"].sum()), int(trt["converted"].sum())

    srm = check_srm(c_n, t_n)
    primary = two_proportion_ztest(c_x, c_n, t_x, t_n)
    n_req_12 = required_sample_size_per_arm(primary["control_rate"], 0.12, 0.05, 0.80)

    # Non-parametric Bootstrap on conversion lift
    rng = np.random.default_rng(seed)
    boot_c = rng.binomial(c_n, primary["control_rate"], size=n_bootstrap) / c_n
    boot_t = rng.binomial(t_n, primary["treatment_rate"], size=n_bootstrap) / t_n
    boot_diff_pp = (boot_t - boot_c) * 100.0
    boot_lo, boot_hi = float(np.percentile(boot_diff_pp, 2.5)), float(np.percentile(boot_diff_pp, 97.5))

    # Bayesian Beta-Binomial posterior (uniform Beta(1,1) prior)
    bayes_c = rng.beta(1 + c_x, 1 + c_n - c_x, size=20000)
    bayes_t = rng.beta(1 + t_x, 1 + t_n - t_x, size=20000)
    prob_b_beats_a = float(np.mean(bayes_t > bayes_c))
    expected_loss_pp = float(np.mean(np.maximum(0.0, bayes_c - bayes_t)) * 100.0)

    # CUPED variance reduction on Revenue per Visitor (RPV)
    cuped_rpv = compute_cuped(
        df["order_value_eur"].to_numpy(dtype=float),
        df["pre_exp_spend_eur"].to_numpy(dtype=float),
        (df["variant"] == "treatment").to_numpy(dtype=bool),
    )

    # Daily cumulative trajectory (Days 1–14) & Week 1 vs Week 2 Novelty Check
    trajectory = []
    for day in range(1, 15):
        sub = df[df["experiment_day"] <= day]
        sc, st = sub[sub["variant"] == "control"], sub[sub["variant"] == "treatment"]
        zt = two_proportion_ztest(int(sc["converted"].sum()), int(len(sc)), int(st["converted"].sum()), int(len(st)))
        trajectory.append({
            "day": int(day),
            "n_total": int(len(sub)),
            "cum_lift_pp": round(float(zt["abs_lift_pp"]), 4),
            "ci_low_pp": round(float(zt["ci_low_pp"]), 4),
            "ci_high_pp": round(float(zt["ci_high_pp"]), 4),
            "p_value": round(float(zt["p_value"]), 6),
        })

    w1 = df[df["experiment_day"] <= 7]
    w2 = df[df["experiment_day"] >= 8]
    w1_z = two_proportion_ztest(int(w1[w1["variant"] == "control"]["converted"].sum()), int((w1["variant"] == "control").sum()),
                                int(w1[w1["variant"] == "treatment"]["converted"].sum()), int((w1["variant"] == "treatment").sum()))
    w2_z = two_proportion_ztest(int(w2[w2["variant"] == "control"]["converted"].sum()), int((w2["variant"] == "control").sum()),
                                int(w2[w2["variant"] == "treatment"]["converted"].sum()), int((w2["variant"] == "treatment").sum()))
    nov_stable = bool(w2_z["abs_lift_pp"] > 0 and w2_z["abs_lift_pp"] >= 0.5 * w1_z["abs_lift_pp"])
    novelty_check = {
        "week1_control_rate": round(float(w1_z["control_rate"]), 5),
        "week1_treatment_rate": round(float(w1_z["treatment_rate"]), 5),
        "week1_lift_pp": round(float(w1_z["abs_lift_pp"]), 3),
        "week1_p": round(float(w1_z["p_value"]), 6),
        "week2_control_rate": round(float(w2_z["control_rate"]), 5),
        "week2_treatment_rate": round(float(w2_z["treatment_rate"]), 5),
        "week2_lift_pp": round(float(w2_z["abs_lift_pp"]), 3),
        "week2_p": round(float(w2_z["p_value"]), 6),
        "status": "STABLE" if nov_stable else "WATCH",
        "note": "El lift se sostiene en Semana 2 sin caída por efecto novedad." if nov_stable else "El lift cayó más del 50% en Semana 2; revisar posible efecto novedad.",
    }

    # Secondary & Guardrails with practical thresholds
    _, rpv_p = stats.ttest_ind(trt["order_value_eur"], ctrl["order_value_eur"], equal_var=False)
    rpv_c, rpv_t = float(ctrl["order_value_eur"].mean()), float(trt["order_value_eur"].mean())
    _, mwu_p = stats.mannwhitneyu(trt["order_value_eur"], ctrl["order_value_eur"], alternative="two-sided")

    err_test = two_proportion_ztest(int(ctrl["checkout_error"].sum()), c_n, int(trt["checkout_error"].sum()), t_n)
    _, lat_p = stats.ttest_ind(trt["latency_ms"], ctrl["latency_ms"], equal_var=False)
    lat_diff = float(trt["latency_ms"].mean()) - float(ctrl["latency_ms"].mean())
    ref_test = two_proportion_ztest(int(ctrl["refunded"].sum()), max(c_x, 1), int(trt["refunded"].sum()), max(t_x, 1))

    guardrails = [
        {"metric": "Revenue / Visitor (EUR)", "control_fmt": f"€{rpv_c:.2f}", "treatment_fmt": f"€{rpv_t:.2f}", "threshold": ">= Control", "p_value": round(float(rpv_p), 6), "status": "PASS" if (rpv_t >= rpv_c or rpv_p >= 0.05) else "FAIL"},
        {"metric": "RPV Mann-Whitney (no param.)", "control_fmt": f"€{rpv_c:.2f}", "treatment_fmt": f"€{rpv_t:.2f}", "threshold": ">= Control", "p_value": round(float(mwu_p), 6), "status": "PASS" if (rpv_t >= rpv_c or mwu_p >= 0.05) else "FAIL"},
        {"metric": "Tasa de error checkout", "control_fmt": f"{err_test['control_rate']*100:.2f}%", "treatment_fmt": f"{err_test['treatment_rate']*100:.2f}%", "threshold": "<= +0.25 pp", "p_value": round(err_test["p_value"], 5), "status": "PASS" if not (err_test["abs_lift_pp"] > 0.25 and err_test["p_value"] < 0.05) else "FAIL"},
        {"metric": "Latencia media (ms)", "control_fmt": f"{float(ctrl['latency_ms'].mean()):.1f} ms", "treatment_fmt": f"{float(trt['latency_ms'].mean()):.1f} ms", "threshold": "<= +25.0 ms", "p_value": round(float(lat_p), 6), "status": "PASS" if not (lat_diff > 25.0 and lat_p < 0.05) else "FAIL"},
        {"metric": "Tasa de reembolso", "control_fmt": f"{ref_test['control_rate']*100:.2f}%", "treatment_fmt": f"{ref_test['treatment_rate']*100:.2f}%", "threshold": "<= +0.50 pp", "p_value": round(ref_test["p_value"], 5), "status": "PASS" if not (ref_test["abs_lift_pp"] > 0.5 and ref_test["p_value"] < 0.05) else "FAIL"},
    ]

    # Segment analysis with Holm-Bonferroni correction
    segments = []
    for dim in ("device", "user_type"):
        for seg_val in sorted(df[dim].unique()):
            sub = df[df[dim] == seg_val]
            sc = sub[sub["variant"] == "control"]
            st = sub[sub["variant"] == "treatment"]
            zt = two_proportion_ztest(int(sc["converted"].sum()), int(len(sc)), int(st["converted"].sum()), int(len(st)))
            segments.append({
                "dimension": dim,
                "segment": str(seg_val),
                "n_control": int(len(sc)),
                "n_treatment": int(len(st)),
                **{k: round(float(v), 6) for k, v in zt.items()},
            })
    p_adj = holm_bonferroni([s["p_value"] for s in segments])
    for s, ph in zip(segments, p_adj):
        s["p_holm"] = round(float(ph), 6)

    all_guard_ok = all(g["status"] == "PASS" for g in guardrails)
    if srm["srm_detected"]:
        verdict = "HOLD"
        reason = "SRM detectado: revisar aleatorización antes de decidir."
    elif primary["p_value"] < 0.05 and primary["abs_lift_pp"] > 0 and all_guard_ok:
        verdict = "SHIP"
        reason = "Lift positivo significativo y todos los guardrails en PASS."
    elif prob_b_beats_a > 0.85 and all_guard_ok:
        verdict = "ITERATE"
        reason = "Señal positiva prometedora pero requiere mayor muestra."
    else:
        verdict = "HOLD"
        reason = "Sin evidencia suficiente o guardrail degradado."

    monthly_visitors = 120000
    avg_aov_eur = float(df[df["converted"] == 1]["order_value_eur"].mean())
    annual_inc = (primary["abs_lift_pp"] / 100.0) * monthly_visitors * 12.0 * avg_aov_eur
    annual_lo = (primary["ci_low_pp"] / 100.0) * monthly_visitors * 12.0 * avg_aov_eur
    annual_hi = (primary["ci_high_pp"] / 100.0) * monthly_visitors * 12.0 * avg_aov_eur

    results = {
        "total_users": int(len(df)),
        "conversions_control": c_x,
        "conversions_treatment": t_x,
        "required_n_per_arm_mde12": n_req_12,
        "srm": srm,
        "primary_conversion": {k: round(float(v), 6) for k, v in primary.items()},
        "bootstrap": {
            "n_resamples": n_bootstrap,
            "ci_low_pp": round(boot_lo, 4),
            "ci_high_pp": round(boot_hi, 4),
        },
        "bayesian": {
            "prob_b_beats_a": round(prob_b_beats_a, 4),
            "expected_loss_pp": round(expected_loss_pp, 4),
        },
        "cuped_rpv": cuped_rpv,
        "novelty_check": novelty_check,
        "daily_trajectory": trajectory,
        "guardrails": guardrails,
        "segments": segments,
        "verdict": verdict,
        "verdict_reason": reason,
        "revenue_impact": {
            "monthly_visitors": monthly_visitors,
            "avg_aov_eur": round(avg_aov_eur, 2),
            "annual_incremental_eur": round(annual_inc, 0),
            "annual_ci_low_eur": round(annual_lo, 0),
            "annual_ci_high_eur": round(annual_hi, 0),
        },
    }

    (output_dir / "ab_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    _render_forest_svg(results["primary_conversion"], segments, figures_dir / "ab_lift_ci.svg")
    _render_bootstrap_svg(boot_diff_pp, prob_b_beats_a, boot_lo, boot_hi, figures_dir / "bootstrap_posterior.svg")
    _render_power_curve_svg(primary["control_rate"], min(c_n, t_n), figures_dir / "power_mde_curve.svg")
    _render_daily_trajectory_svg(trajectory, figures_dir / "daily_trajectory.svg")
    _build_demo_html(results, demo_path)
    return results


def main() -> None:
    res = run_analysis(regenerate=True)
    print(json.dumps({
        "verdict": res["verdict"],
        "lift_pp": res["primary_conversion"]["abs_lift_pp"],
        "p_value": res["primary_conversion"]["p_value"],
        "cuped_vr_pct": res["cuped_rpv"]["variance_reduction_pct"],
        "novelty_status": res["novelty_check"]["status"],
        "annual_incremental_eur": res["revenue_impact"]["annual_incremental_eur"],
    }, indent=2))


if __name__ == "__main__":
    main()
