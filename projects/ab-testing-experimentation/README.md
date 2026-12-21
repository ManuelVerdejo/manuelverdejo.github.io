# Product A/B Testing & Experimentation — Checkout Redesign

Statistical experimentation framework evaluating a simplified 1-page checkout redesign over **14 days** and **`N = 28,000` randomized users** (`control` vs `treatment`).

- **Interactive Demo, Presets & Live Calculator (Light/Dark):** [`demo.html`](demo.html)
- **Automated Tests:** [`tests/test_ab_analysis.py`](tests/test_ab_analysis.py)

## Statistical Methodology
1. **Power & Sample Size Planning:** Two-sided z-test sizing (`alpha = 0.05`, `power = 0.80` and `0.90`) across relative MDEs.
2. **Data Integrity (SRM):** Chi-square goodness-of-fit test (`p < 0.01` halts decision on Sample Ratio Mismatch).
3. **Primary Metric (Conversion Rate):** Two-proportion z-test, 95% unpooled Wald CI, 4,000-resample bootstrap CI, and Bayesian Beta-Binomial `P(B > A)` with expected loss.
4. **CUPED Variance Reduction (RPV):** Pre-experiment covariate adjustment (`pre_exp_spend_eur`) shrinking Revenue-per-Visitor standard error and increasing statistical sensitivity.
5. **Temporal Stability & Novelty Check:** Daily cumulative lift trajectory (Days 1–14) with 95% CI band and Week 1 vs Week 2 comparison.
6. **Guardrails & Practical Thresholds:** RPV (Welch t-test + Mann-Whitney U), checkout error rate, latency (ms), and refund rate compared against practical non-inferiority bounds.
7. **Heterogeneity & Multiple Testing:** Device (`Mobile`/`Desktop`) and user type (`New`/`Returning`) segments adjusted with **Holm-Bonferroni**.

## Visual Results

| Conversion Lift Forest Plot | 14-Day Cumulative Trajectory |
| :---: | :---: |
| ![Conversion Lift Forest Plot](figures/ab_lift_ci.svg) | ![Daily Trajectory](figures/daily_trajectory.svg) |

| Bootstrap Lift Distribution | Power & Sample Size Curve |
| :---: | :---: |
| ![Bootstrap Posterior](figures/bootstrap_posterior.svg) | ![Power Curve](figures/power_mde_curve.svg) |

## Run Locally

```bash
pip install -r requirements.txt
python run_ab_analysis.py
pytest tests/ -v
```
