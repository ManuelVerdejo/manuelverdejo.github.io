
"""
Evaluador de Calidad de Explicaciones XAI
Fidelidad, Estabilidad y Consistencia
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional

logger = logging.getLogger(__name__)


class XAIEvaluator:
    """Evaluador empírico de calidad de explicaciones XAI"""
    
    def __init__(self, model, shap_explainer=None, lime_explainer=None):
        self.model = model
        self.shap_explainer = shap_explainer
        self.lime_explainer = lime_explainer
    
    def compute_fidelity(
        self,
        X: pd.DataFrame,
        n_samples: int = 100,
        shap_values: Optional[np.ndarray] = None,
        lime_explanations: Optional[Dict] = None,
    ) -> Dict[str, float]:
        """Calcula la fidelidad empírica de SHAP y LIME frente a las predicciones del modelo."""
        logger.info("Calculando fidelidad empírica...")
        if len(X) > n_samples:
            X_sample = X.sample(n_samples, random_state=42)
        else:
            X_sample = X

        shap_fidelity = 0.0
        if self.shap_explainer is not None:
            try:
                sv = shap_values if shap_values is not None and len(shap_values) == len(X_sample) else self.shap_explainer.explain(X_sample)
                preds = np.asarray(self.model.predict_proba(X_sample), dtype=float)
                base_val = getattr(self.shap_explainer, '_expected_value', float(np.mean(preds)))
                exp = getattr(self.shap_explainer, 'explainer', None)
                if exp is not None and hasattr(exp, 'expected_value'):
                    ev = exp.expected_value
                    base_val = float(ev[1] if isinstance(ev, (list, np.ndarray)) and len(ev) > 1 else np.ravel(ev)[0])
                recon = np.clip(base_val + np.asarray(sv).sum(axis=1), 0.0, 1.0)
                mae = float(np.mean(np.abs(preds - recon)))
                shap_fidelity = float(max(0.0, 1.0 - mae))
            except Exception as exc:
                logger.warning(f"No se pudo evaluar fidelidad SHAP: {exc}")

        lime_fidelity = 0.0
        if self.lime_explainer is not None:
            try:
                scores = []
                for idx in range(min(5, len(X_sample))):
                    exp = self.lime_explainer.explain_instance(X_sample.iloc[idx], num_features=min(10, X_sample.shape[1]), num_samples=150)
                    if hasattr(exp, 'score') and exp.score is not None:
                        scores.append(max(0.0, min(1.0, float(exp.score))))
                if scores:
                    lime_fidelity = float(np.mean(scores))
            except Exception as exc:
                logger.warning(f"No se pudo evaluar fidelidad LIME: {exc}")

        active = [v for v in (shap_fidelity, lime_fidelity) if v > 0]
        return {
            'shap': float(shap_fidelity),
            'lime': float(lime_fidelity),
            'average': float(np.mean(active)) if active else 0.0,
        }
    
    def compute_consistency(
        self,
        X: pd.DataFrame,
        shap_values: Optional[np.ndarray] = None,
        lime_explanations: Optional[Dict] = None,
        top_k: int = 10,
    ) -> Dict[str, float]:
        """Calcula consistencia empírica entre SHAP y LIME usando Jaccard en top-k features."""
        logger.info("Calculando consistencia entre métodos XAI...")
        if shap_values is None or not lime_explanations:
            return {'shap_lime_agreement': 0.0, 'overall_consistency': 0.0, 'mean_consistency': 0.0}

        feature_names = list(X.columns)
        mean_abs_shap = np.abs(np.asarray(shap_values)).mean(axis=0)
        top_shap_idx = np.argsort(mean_abs_shap)[::-1][:top_k]
        shap_top = {feature_names[i] for i in top_shap_idx}
        shap_signs = {feature_names[i]: np.sign(np.mean(shap_values[:, i])) for i in top_shap_idx}

        jaccards, sign_agrees = [], []
        for _, contrib_df in lime_explanations.items():
            if contrib_df is None or len(contrib_df) == 0:
                continue
            lime_top_df = contrib_df.head(top_k)
            lime_top = set(lime_top_df['feature'].astype(str))
            union = shap_top | lime_top
            jaccards.append(len(shap_top & lime_top) / len(union) if union else 0.0)
            common = shap_top & lime_top
            if common:
                agrees = [
                    np.sign(lime_top_df.loc[lime_top_df['feature'] == f, 'contribution'].iloc[0]) == shap_signs[f]
                    for f in common
                ]
                sign_agrees.append(float(np.mean(agrees)))

        jac = float(np.mean(jaccards)) if jaccards else 0.0
        sign = float(np.mean(sign_agrees)) if sign_agrees else 0.0
        overall = 0.5 * (jac + sign)
        return {
            'shap_lime_agreement': jac,
            'overall_consistency': overall,
            'mean_consistency': overall,
        }
    
    def compute_stability(
        self,
        X: pd.DataFrame,
        num_perturbations: int = 10,
        noise_level: float = 0.01
    ) -> Dict[str, float]:
        """Calcula estabilidad real mediante perturbación gaussiana de características."""
        logger.info("Calculando estabilidad empírica...")
        rng = np.random.default_rng(42)
        shap_stab = 0.0
        if self.shap_explainer is not None and len(X) > 0:
            x0 = X.iloc[:min(5, len(X))]
            trials = []
            for _ in range(max(2, min(num_perturbations, 10))):
                noisy = x0 + rng.normal(0.0, noise_level, x0.shape)
                trials.append(self.shap_explainer.explain(noisy))
            shap_stab = float(XAIQualityMetrics.stability_score(trials))

        lime_stab = 0.0
        if self.lime_explainer is not None and len(X) > 0:
            try:
                res = self.lime_explainer.evaluate_stability(X.iloc[0], n_trials=min(5, num_perturbations), num_features=min(10, X.shape[1]))
                lime_stab = float(res.get('stability_score', 0.0))
            except Exception:
                lime_stab = 0.0

        active = [v for v in (shap_stab, lime_stab) if v > 0]
        return {
            'shap_stability': shap_stab,
            'lime_stability': lime_stab,
            'average_stability': float(np.mean(active)) if active else 0.0,
            'std_stability': float(np.std(active)) if active else 0.0,
        }
    
    def compute_feature_agreement(
        self,
        shap_importance: Optional[pd.DataFrame] = None,
        lime_explanations: Optional[Dict] = None,
        top_k: int = 10
    ) -> Dict[str, float]:
        """Calcula acuerdo real de top-k características y signos entre SHAP y LIME."""
        logger.info("Calculando acuerdo de features...")
        if shap_importance is None or len(shap_importance) == 0 or not lime_explanations:
            return {'jaccard_similarity': 0.0, 'sign_agreement': 0.0, 'top_k': top_k, 'agreement_score': 0.0}

        shap_head = shap_importance.head(top_k)
        shap_top = set(shap_head['feature'].astype(str))
        shap_signs = dict(zip(shap_head['feature'].astype(str), np.sign(shap_head['mean_shap'])))

        jaccards, sign_agreements = [], []
        for _, contrib_df in lime_explanations.items():
            if contrib_df is None or len(contrib_df) == 0:
                continue
            lime_head = contrib_df.head(top_k)
            lime_top = set(lime_head['feature'].astype(str))
            union = shap_top | lime_top
            jaccards.append(len(shap_top & lime_top) / len(union) if union else 0.0)
            common = shap_top & lime_top
            if common:
                agreements = [
                    np.sign(lime_head.loc[lime_head['feature'] == f, 'contribution'].iloc[0]) == shap_signs[f]
                    for f in common
                ]
                sign_agreements.append(float(np.mean(agreements)))

        jac = float(np.mean(jaccards)) if jaccards else 0.0
        sign = float(np.mean(sign_agreements)) if sign_agreements else 0.0
        return {
            'jaccard_similarity': jac,
            'sign_agreement': sign,
            'top_k': top_k,
            'agreement_score': 0.5 * (jac + sign),
        }


class XAIQualityMetrics:
    """Métricas de calidad XAI"""
    
    @staticmethod
    def fidelity_score(model, X: pd.DataFrame, explanations: Dict) -> float:
        """Calcula score de fidelidad real a partir de predicciones y reconstrucción explicada."""
        if 'predictions' in explanations and 'reconstructions' in explanations:
            mae = float(np.mean(np.abs(np.asarray(explanations['predictions']) - np.asarray(explanations['reconstructions']))))
            return float(max(0.0, 1.0 - mae))
        return 0.0
    
    @staticmethod
    def consistency_score(shap_values: np.ndarray, lime_values: np.ndarray, top_k: int = 10) -> float:
        """Calcula Jaccard entre las top-k features de SHAP y LIME."""
        s_top = set(np.argsort(np.abs(np.asarray(shap_values)).mean(axis=0))[-top_k:])
        l_top = set(np.argsort(np.abs(np.asarray(lime_values)).mean(axis=0))[-top_k:])
        union = s_top | l_top
        return float(len(s_top & l_top) / len(union)) if union else 0.0
    
    @staticmethod
    def stability_score(explanations_trials: List[np.ndarray]) -> float:
        """Calcula score de estabilidad inversamente proporcional a la varianza entre trials."""
        if not explanations_trials:
            return 0.0
        stacked = np.stack([np.asarray(e) for e in explanations_trials], axis=0)
        mean_variance = float(np.std(stacked, axis=0).mean())
        return float(min(1.0 / (1.0 + mean_variance), 1.0))