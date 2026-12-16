# Double / Debiased Machine Learning (DML) Framework

Causal inference framework implementing **Double/Debiased Machine Learning** (Chernozhukov et al., 2018) with `doubleml` and `scikit-learn` auxiliary learners for orthogonalized causal effect estimation (PLR, PLIV), Heterogeneous Treatment Effects (CATE), and Monte Carlo asymptotic validation.

## Files
- [`DoubleDebiased.py`](DoubleDebiased.py) — DML estimators, cross-fitting, Monte Carlo validation, and diagnostic plots.
- [`Manual.pdf`](Manual.pdf) — Mathematical & implementation manual.

## Quick Start
```bash
pip install numpy pandas matplotlib seaborn scikit-learn doubleml
python DoubleDebiased.py
```
