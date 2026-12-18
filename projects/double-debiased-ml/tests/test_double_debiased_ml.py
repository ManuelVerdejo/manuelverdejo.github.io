import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import DoubleDebiased as dml


def test_data_generator_and_report_zero_se(tmp_path):
    plr_df = dml.DataGenerator.generate_plr_data(n=120, dim_x=5, theta=0.8, complexity="linear", seed=10)
    assert plr_df.shape == (120, 7)

    pliv_df = dml.DataGenerator.generate_pliv_data(n=100, dim_x=4, theta=0.5, instrument_strength="strong", seed=11)
    assert {"z", "d", "y"}.issubset(pliv_df.columns)

    het_df = dml.DataGenerator.generate_heterogeneous_data(n=100, dim_x=4, heterogeneity_type="threshold", seed=12)
    assert "true_cate" in het_df.columns

    cfg = dml.DMLConfig(output_dir=str(tmp_path), verbose=False)
    gen = dml.ReportGenerator(cfg)
    res = dml.DMLResults(theta=0.5, se=0.0, ci_lower=0.5, ci_upper=0.5, pvalue=0.0, model_type="PLR", n_obs=120)
    out_html = gen.generate_html_report(res, output_path=str(tmp_path / "report.html"))
    assert Path(out_html).exists()
    content = Path(out_html).read_text(encoding="utf-8")
    assert "inf" in content.lower()


def test_montecarlo_guards_and_dml_estimation(tmp_path):
    cfg = dml.DMLConfig(output_dir=str(tmp_path), verbose=False, n_folds=2, n_rep=1, hpo_enabled=False, use_stacking=False, n_bootstrap=0)
    validator = dml.MonteCarloValidator(cfg)
    with pytest.raises(ValueError, match="no soportado"):
        validator.run_simulation(n_sim=1, n_obs=50, dim_x=3, theta_true=0.0, model_type="unknown")

    if not dml.DOUBLEML_AVAILABLE:
        pytest.skip("doubleml not installed in environment")

    df = dml.DataGenerator.generate_plr_data(n=200, dim_x=4, theta=0.5, complexity="linear", seed=42)
    engine = dml.AdvancedDMLEngine(cfg)
    est = engine.estimate_plr(df, y_col="y", d_col="d", x_cols=[f"X{i}" for i in range(1, 5)])
    assert np.isfinite(est.theta) and est.se > 0
