import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.utils.config import Config
from src.data_processing import MIMICDataProcessor
from src.models.tabnet_model import TabNetClassifier
from src.explainability.counterfactual import DiCEGenerator
from src.explainability.shap_explainer import SHAPExplainer
from src.explainability.lime_explainer import LIMEExplainer
from src.evaluation.xai_evaluator import XAIEvaluator
from src.fairness.bias_auditor import BiasAuditor
from src.visualization.dashboard_generator import extract_max_dp_diff
from src.reporting.report_generator import ReportGenerator


def test_data_processor_split_no_leakage_and_anion_gap():
    cfg = Config(Config._default_config())
    proc = MIMICDataProcessor(cfg)
    raw = proc._simulate_mimic_data(n_samples=120, seed=42)
    feat = proc.engineer_features(raw, seed=42)
    assert feat["anion_gap"].std() > 0.1

    X_train, X_test, y_train, y_test = proc.split_data(feat, test_size=0.25, random_state=42)
    assert len(X_train) == 90 and len(X_test) == 30
    assert X_train.isna().sum().sum() == 0
    assert X_test.isna().sum().sum() == 0
    assert "race" in proc.test_protected_df.columns
    assert set(proc.test_protected_df["race"].unique()).issubset({"White", "Black", "Hispanic", "Asian", "Other"})


def test_dice_gradient_validity_immutability_and_xai_evaluator():
    rng = np.random.default_rng(7)
    X_train = pd.DataFrame({
        "f1": rng.normal(0, 1, 80),
        "f2": rng.normal(0, 1, 80),
        "race_encoded": rng.integers(0, 2, 80),
    })
    y_train = pd.Series((X_train["f1"] + 0.5 * X_train["f2"] > 0).astype(int))

    cfg = Config({"model": {"max_epochs": 5}})
    clf = TabNetClassifier(cfg)
    clf.fit(X_train, y_train, eval_set=[(X_train, y_train)], max_epochs=5)

    dice = DiCEGenerator(clf, X_train, protected_attributes=["race_encoded"])
    # Instance predicted as class 1 -> target_class = 0 counterfactuals
    pos_inst = X_train[clf.predict(X_train) == 1].iloc[:1].copy()
    cfs = dice.generate(pos_inst, total_CFs=3, desired_class="opposite")
    assert len(cfs) >= 1
    for cf in cfs:
        assert cf["values"]["race_encoded"] == pos_inst["race_encoded"].iloc[0]

    qual = dice.evaluate_quality(cfs, X_instance=pos_inst)
    assert qual["validity_rate"] > 0.0

    # Empirical evaluator (no hardcoded magic values)
    shap_exp = SHAPExplainer(clf, X_train)
    sv = shap_exp.explain(X_train.iloc[:10])
    lime_exp = LIMEExplainer(clf, X_train)
    lime_local = {0: lime_exp.extract_feature_contributions(lime_exp.explain_instance(X_train.iloc[0], num_features=3))}
    evaluator = XAIEvaluator(clf, shap_exp, lime_exp)
    fid = evaluator.compute_fidelity(X_train.iloc[:10], n_samples=10, shap_values=sv, lime_explanations=lime_local)
    cons = evaluator.compute_consistency(X_train.iloc[:10], sv, lime_local, top_k=3)
    assert 0.0 <= fid["shap"] <= 1.0
    assert 0.0 <= cons["overall_consistency"] <= 1.0


def test_fairness_and_report_generator_isolated(tmp_path):
    X = pd.DataFrame({"race": ["A", "A", "B", "B"], "x": [1.0, 2.0, -1.0, -2.0]})
    y = pd.Series([1, 0, 1, 0])
    y_pred = np.array([1, 1, 0, 0])
    auditor = BiasAuditor(model=None, protected_attributes=["race"])
    fm = auditor.compute_fairness_metrics(X, y, y_pred)
    dp_gap = extract_max_dp_diff(fm)
    assert np.isclose(dp_gap, 1.0)

    shap_vals = np.array([[0.3, 0.2], [0.2, 0.1], [-0.1, -0.2], [-0.2, -0.1]])
    decomp = auditor.decompose_bias_with_shap(X, shap_vals, "race")
    assert not decomp.empty

    cfg = Config(Config._default_config())
    rg = ReportGenerator(
        {"metrics": {"auc": 0.91, "f1": 0.84, "precision": 0.85, "recall": 0.83},
         "xai_quality": {"fidelity": {"shap": 0.9, "lime": 0.7, "average": 0.8}},
         "fairness": {"fairness_metrics": fm}},
        cfg,
    )
    out_md = tmp_path / "doc.md"
    rg.generate_technical_report(str(tmp_path / "tech.pdf"))
    rg.generate_markdown_docs(str(out_md))
    assert (tmp_path / "tech.txt").exists()
    assert "0.910" in (tmp_path / "tech.txt").read_text(encoding="utf-8")
    assert out_md.exists()
