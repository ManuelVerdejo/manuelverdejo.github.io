# Double / Debiased Machine Learning (DML) Framework

Causal inference framework implementing **Double/Debiased Machine Learning** (Chernozhukov et al., 2018) with `doubleml`, `econml`, and `scikit-learn` auxiliary learners for orthogonalized causal effect estimation (**PLR**, **PLIV**, **IRM**), Heterogeneous Treatment Effects (**CATE** via `CausalForestDML` / `LinearDML`), and seeded Monte Carlo asymptotic validation.

## Files
- [`DoubleDebiased.py`](DoubleDebiased.py) — DML estimators (`PLR`, `PLIV`, `IRM`), cross-fitting, `econml` CATE estimators, Monte Carlo validator, and diagnostic plots.
- [`tests/test_double_debiased_ml.py`](tests/test_double_debiased_ml.py) — Automated `pytest` suite (with optional `doubleml` dependency guard).
- [`Manual.pdf`](Manual.pdf) — Mathematical & implementation manual.

## Quick Start
```bash
pip install numpy pandas matplotlib seaborn scikit-learn doubleml econml pytest
python DoubleDebiased.py --example 1
pytest tests/ -v
```
