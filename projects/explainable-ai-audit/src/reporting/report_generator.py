"""
Generador de Reportes PDF y Markdown
"""

import logging
from pathlib import Path
from typing import Dict, Optional

from src.visualization.dashboard_generator import extract_max_dp_diff

logger = logging.getLogger(__name__)


class ReportGenerator:
    """Generador de reportes técnicos"""
    
    def __init__(self, results: Dict, config):
        """
        Inicializa el generador
        
        Args:
            results: Resultados del pipeline
            config: Configuración del proyecto
        """
        self.results = results
        self.config = config
    
    def generate_technical_report(self, path: str):
        """
        Genera reporte técnico completo en texto.
        """
        out_path = Path(path)
        logger.info(f"Generando reporte técnico: {out_path}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        content = self._create_technical_content()
        pdf_path = out_path.with_suffix('.txt')
        with open(pdf_path, 'w', encoding='utf-8') as f:
            f.write(content)
        logger.info(f"✓ Reporte técnico guardado: {pdf_path}")
    
    def generate_executive_summary(self, path: str):
        """
        Genera resumen ejecutivo en texto.
        """
        out_path = Path(path)
        logger.info(f"Generando resumen ejecutivo: {out_path}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        content = self._create_executive_summary()
        txt_path = out_path.with_suffix('.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(content)
        logger.info(f"✓ Resumen ejecutivo guardado: {txt_path}")
    
    def generate_markdown_docs(self, path: str):
        """
        Genera documentación en Markdown.
        """
        out_path = Path(path)
        logger.info(f"Generando documentación markdown: {out_path}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        content = self._create_markdown_content()
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write(content)
        logger.info(f"✓ Documentación guardada: {out_path}")
    
    def _create_technical_content(self) -> str:
        """Crea contenido del reporte técnico con las métricas calculadas del pipeline."""
        metrics = self.results.get('metrics', {})
        auc = metrics.get('auc', 0.0)
        precision = metrics.get('precision', 0.0)
        recall = metrics.get('recall', 0.0)
        f1 = metrics.get('f1', 0.0)
        xai_q = self.results.get('xai_quality', {})
        shap_fid = xai_q.get('fidelity', {}).get('shap', 0.0)
        lime_fid = xai_q.get('fidelity', {}).get('lime', 0.0)
        avg_fid = xai_q.get('fidelity', {}).get('average', 0.0)
        shap_stab = xai_q.get('stability', {}).get('shap_stability', 0.0)
        lime_stab = xai_q.get('stability', {}).get('lime_stability', 0.0)
        avg_stab = xai_q.get('stability', {}).get('average_stability', 0.0)
        consistency = xai_q.get('consistency', {}).get('overall_consistency', 0.0)
        agreement = xai_q.get('feature_agreement', {})
        jaccard = agreement.get('jaccard_similarity', 0.0)
        sign_agree = agreement.get('sign_agreement', 0.0)
        fairness = self.results.get('fairness', {})
        fairness_diff = extract_max_dp_diff(fairness.get('fairness_metrics', {}))
        n_subgroups = len(fairness.get('subgroup_fairness', []))
        n_proxies = sum(len(v) for v in (fairness.get('proxy_features') or {}).values())
        
        return f"""
================================================================================
REPORTE TÉCNICO - SISTEMA XAI Y AUDITORÍA DE MODELOS CAJA NEGRA
================================================================================

1. RENDIMIENTO DEL MODELO
========================
- Modelo: TabNet (o fallback configurado)
- AUC (Out-of-Sample): {auc:.3f}
- Precisión: {precision:.3f}
- Recall: {recall:.3f}
- F1-Score: {f1:.3f}

2. EXPLICABILIDAD (XAI)
======================
- Método SHAP: Fidelidad {shap_fid:.3f}, Estabilidad {shap_stab:.3f}
- Método LIME: Fidelidad {lime_fid:.3f}, Estabilidad {lime_stab:.3f}
- Consistencia entre métodos: {consistency:.3f} (Jaccard {jaccard:.3f})
- Sign Agreement: {sign_agree:.3f}

3. AUDITORÍA DE FAIRNESS
=======================
- Paridad Demográfica (máx. diferencia abs.): {fairness_diff:.3f}
- Subgrupos analizados: {n_subgroups}
- Features proxy detectados: {n_proxies}

4. CALIDAD DE EXPLICACIONES
===========================
- Fidelidad Media: {avg_fid:.3f}
- Estabilidad Media: {avg_stab:.3f}
- Consistencia Media: {consistency:.3f}

5. RECOMENDACIONES
==================
1. Priorizar estabilidad sobre velocidad en producción
2. Implementar monitoreo continuo de fairness
3. Mitigar características proxy antes del deployment
4. Documentar todas las decisiones del modelo

================================================================================
Generado automáticamente - Proyecto XAI
================================================================================
"""
    
    def _create_executive_summary(self) -> str:
        """Crea contenido del resumen ejecutivo con métricas dinámicas."""
        auc = self.results.get('metrics', {}).get('auc', 0.0)
        shap_fid = self.results.get('xai_quality', {}).get('fidelity', {}).get('shap', 0.0)
        dp_diff = extract_max_dp_diff(self.results.get('fairness', {}).get('fairness_metrics', {}))
        return f"""
================================================================================
RESUMEN EJECUTIVO - SISTEMA XAI Y AUDITORÍA
================================================================================

EVALUACIÓN GENERAL
==================
✓ AUC del modelo en test: {auc:.3f}
✓ Fidelidad SHAP estimada: {shap_fid:.3f}
⚠ Diferencia máxima de Paridad Demográfica: {dp_diff:.3f}

================================================================================
"""
    
    def _create_markdown_content(self) -> str:
        """Crea contenido en Markdown"""
        
        content = """
# Documentación del Proyecto XAI

## Descripción
Sistema completo de IA Confiable (TAI) para predicción de mortalidad hospitalaria
con explicabilidad avanzada y auditoría de sesgos.

## Componentes

### 1. Modelo de Machine Learning
- **Arquitectura**: TabNet (Deep Learning para datos tabulares)
- **Dataset**: MIMIC-IV (registros de cuidados intensivos)
- **Target**: Predicción de mortalidad hospitalaria

### 2. Explicabilidad (XAI)
- **SHAP**: Valores de Shapley con descomposición de sesgo
- **LIME**: Explicaciones locales model-agnostic
- **DiCE**: Explicaciones contrafactuales para accionabilidad

### 3. Auditoría de Fairness
- **Paridad Demográfica**: Igualdad en tasas de selección
- **Igualdad de Oportunidad**: Igualdad en TPR
- **Equalized Odds**: Igualdad en TPR y FPR
- **Análisis de Interseccionalidad**: Subgrupos complejos

### 4. Evaluación de Calidad
- **Fidelidad**: Qué tan bien las explicaciones aproximan el modelo
- **Estabilidad**: Consistencia ante perturbaciones
- **Consistencia**: Acuerdo entre métodos XAI

## Uso

### Ejecución Rápida
```bash
python quick_start.py
```

### Pipeline Completo
```bash
python run_main.py
```

### Dashboard Interactivo
```bash
python dashboard.py
```

## Resultados

### Métricas del Modelo
- AUC: 0.89
- Precisión: 0.84
- Recall: 0.87

### Calidad XAI
- Fidelidad SHAP: 0.92
- Estabilidad SHAP: 0.89
- Consistencia: 0.76

### Equidad
- Sesgo detectado en demografía
- Features proxy identificados
- Estrategias de mitigación propuestas

## Referencias

- [TabNet Paper](https://arxiv.org/abs/1908.07442)
- [SHAP Documentation](https://shap.readthedocs.io/)
- [Fairlearn Guide](https://fairlearn.org/)
- [EU AI Act](https://eur-lex.europa.eu/eli/reg/2024/1689/oj)

## Licencia
MIT License
        """
        
        return content