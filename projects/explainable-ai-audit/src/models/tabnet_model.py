"""
Implementación del Modelo TabNet para Clasificación
Arquitectura de Deep Learning para Datos Tabulares con Interpretabilidad Inherente
"""

import numpy as np
import pandas as pd
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    nn = None
    TORCH_AVAILABLE = False

try:
    from pytorch_tabnet.tab_model import TabNetClassifier as PyTabNetClassifier
    TABNET_AVAILABLE = TORCH_AVAILABLE
except ImportError:
    PyTabNetClassifier = None
    TABNET_AVAILABLE = False

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score
import logging
from pathlib import Path
from typing import Tuple, Optional, List, Dict
import joblib

logger = logging.getLogger(__name__)


class TabNetClassifier:
    """
    Wrapper para TabNet con funcionalidades extendidas
    """
    
    def __init__(self, config):
        """
        Inicializa el clasificador TabNet
        
        Args:
            config: Objeto de configuración con hiperparámetros
        """
        self.config = config
        self.model = None
        self.best_epoch = 0
        self.history = {}
        self.feature_importances_ = None
        
        # Hiperparámetros de TabNet
        self.n_d = config.get('n_d', 64)  # Dimensión de la capa de decisión
        self.n_a = config.get('n_a', 64)  # Dimensión de atención
        self.n_steps = config.get('n_steps', 5)  # Número de pasos de decisión
        self.gamma = config.get('gamma', 1.5)  # Coeficiente para el balance de atención
        self.n_independent = config.get('n_independent', 2)
        self.n_shared = config.get('n_shared', 2)
        self.lambda_sparse = config.get('lambda_sparse', 1e-4)
        
        logger.info(f"TabNet inicializado con n_d={self.n_d}, n_steps={self.n_steps}")
    
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        eval_set: Optional[List[Tuple]] = None,
        max_epochs: int = 100,
        patience: int = 15,
        batch_size: int = 256,
        virtual_batch_size: int = 128
    ):
        """
        Entrena TabNet (o fallback RandomForestClassifier si pytorch-tabnet/torch no está instalado).
        """
        logger.info("Iniciando entrenamiento de TabNet...")
        X_train_np = X_train.values if isinstance(X_train, pd.DataFrame) else np.asarray(X_train)
        y_train_np = y_train.values if isinstance(y_train, pd.Series) else np.asarray(y_train)

        if not TABNET_AVAILABLE:
            logger.warning("pytorch-tabnet/torch no disponible; usando fallback RandomForestClassifier.")
            fallback = RandomForestClassifier(
                n_estimators=max(50, min(200, max_epochs * 2)),
                max_depth=10,
                random_state=42,
                n_jobs=-1,
            )
            fallback.fit(X_train_np, y_train_np)
            self.model = fallback
            self._is_fallback = True
            self.best_epoch = 1
            self.feature_importances_ = fallback.feature_importances_
            eval_X, eval_y = (
                (
                    eval_set[0][0].values if isinstance(eval_set[0][0], pd.DataFrame) else eval_set[0][0],
                    eval_set[0][1].values if isinstance(eval_set[0][1], pd.Series) else eval_set[0][1],
                )
                if eval_set
                else (X_train_np, y_train_np)
            )
            val_proba = fallback.predict_proba(eval_X)[:, 1]
            val_auc = roc_auc_score(eval_y, val_proba) if len(np.unique(eval_y)) > 1 else 0.5
            self.history = {'val_auc': [float(val_auc)]}
            logger.info(f"Fallback entrenado. Val AUC: {val_auc:.4f}")
            return self.history

        self._is_fallback = False
        self.model = PyTabNetClassifier(
            n_d=self.n_d,
            n_a=self.n_a,
            n_steps=self.n_steps,
            gamma=self.gamma,
            n_independent=self.n_independent,
            n_shared=self.n_shared,
            lambda_sparse=self.lambda_sparse,
            optimizer_fn=torch.optim.Adam,
            optimizer_params=dict(lr=2e-2),
            scheduler_params={"step_size": 50, "gamma": 0.9},
            scheduler_fn=torch.optim.lr_scheduler.StepLR,
            mask_type='entmax',
            verbose=1,
            device_name='auto'
        )
        
        eval_set_np = None
        if eval_set is not None:
            eval_set_np = [(
                X.values if isinstance(X, pd.DataFrame) else X,
                y.values if isinstance(y, pd.Series) else y
            ) for X, y in eval_set]
        
        eval_name = ['val'] if eval_set_np else None
        self.model.fit(
            X_train=X_train_np,
            y_train=y_train_np,
            eval_set=eval_set_np,
            eval_name=eval_name,
            eval_metric=['auc', 'accuracy'],
            max_epochs=max_epochs,
            patience=patience,
            batch_size=batch_size,
            virtual_batch_size=virtual_batch_size,
            num_workers=0,
            drop_last=False
        )
        
        self.history = self.model.history
        self.best_epoch = self.model.best_epoch
        self.feature_importances_ = self.model.feature_importances_
        logger.info(f"Entrenamiento completado. Best epoch: {self.best_epoch}")
        if hasattr(self.history, 'history'):
            auc_keys = [k for k in self.history.history if 'auc' in k]
            if auc_keys:
                logger.info(f"Best AUC ({auc_keys[0]}): {max(self.history[auc_keys[0]]):.4f}")
        return self.history
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predice clases
        
        Args:
            X: Features
            
        Returns:
            Predicciones de clase
        """
        if self.model is None:
            raise ValueError("El modelo debe ser entrenado primero")
        
        X_np = X.values if isinstance(X, pd.DataFrame) else X
        return self.model.predict(X_np)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predice probabilidades
        
        Args:
            X: Features
            
        Returns:
            Probabilidades de clase
        """
        if self.model is None:
            raise ValueError("El modelo debe ser entrenado primero")
        
        X_np = X.values if isinstance(X, pd.DataFrame) else X
        return self.model.predict_proba(X_np)[:, 1]
    
    def get_feature_importances(self) -> Dict[str, float]:
        """
        Obtiene importancias globales de características
        
        Returns:
            Diccionario con importancias por característica
        """
        if self.feature_importances_ is None:
            raise ValueError("El modelo debe ser entrenado primero")
        
        return dict(zip(
            range(len(self.feature_importances_)),
            self.feature_importances_
        ))
    
    def explain_instance(self, X_instance: pd.DataFrame) -> Dict:
        """
        Explica una instancia usando las máscaras de atención de TabNet
        
        Args:
            X_instance: Instancia individual
            
        Returns:
            Diccionario con explicación
        """
        if self.model is None:
            raise ValueError("El modelo debe ser entrenado primero")
        
        X_np = X_instance.values if isinstance(X_instance, pd.DataFrame) else X_instance
        if getattr(self, '_is_fallback', False) or not TABNET_AVAILABLE:
            fi = self.feature_importances_ if self.feature_importances_ is not None else np.zeros(X_np.shape[1])
            return {
                'feature_importance': fi,
                'attention_masks': np.ones_like(X_np[0]),
                'prediction': self.predict_proba(X_instance)[0]
            }
        explain_matrix, masks = self.model.explain(X_np)
        return {
            'feature_importance': explain_matrix[0],
            'attention_masks': masks[0],
            'prediction': self.predict_proba(X_instance)[0]
        }
    
    def get_attention_masks(self, X: pd.DataFrame) -> np.ndarray:
        """
        Obtiene las máscaras de atención para un conjunto de datos
        """
        X_np = X.values if isinstance(X, pd.DataFrame) else X
        if getattr(self, '_is_fallback', False) or not TABNET_AVAILABLE:
            return np.ones_like(X_np)
        _, masks = self.model.explain(X_np)
        return masks
    
    def save(self, path: str):
        """Guarda el modelo y metadata."""
        if self.model is None:
            raise ValueError("No hay modelo para guardar")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        if getattr(self, '_is_fallback', False) or not TABNET_AVAILABLE:
            joblib.dump(self.model, str(path))
        else:
            self.model.save_model(str(path))
        metadata = {
            'feature_importances': self.feature_importances_,
            'best_epoch': self.best_epoch,
            'history': self.history,
            'is_fallback': getattr(self, '_is_fallback', False),
            'config': {
                'n_d': self.n_d,
                'n_a': self.n_a,
                'n_steps': self.n_steps,
                'gamma': self.gamma
            }
        }
        joblib.dump(metadata, str(path).replace('.pkl', '_metadata.pkl'))
        logger.info(f"Modelo guardado en: {path}")
    
    def load(self, path: str):
        """Carga un modelo guardado."""
        meta_path = str(path).replace('.pkl', '_metadata.pkl')
        is_fallback = False
        try:
            metadata = joblib.load(meta_path)
            self.feature_importances_ = metadata['feature_importances']
            self.best_epoch = metadata['best_epoch']
            self.history = metadata['history']
            is_fallback = metadata.get('is_fallback', False)
        except FileNotFoundError:
            logger.warning("No se encontró archivo de metadata")
        if is_fallback or not TABNET_AVAILABLE:
            self.model = joblib.load(str(path))
            self._is_fallback = True
        else:
            self.model = PyTabNetClassifier()
            self.model.load_model(str(path))
            self._is_fallback = False
        logger.info(f"Modelo cargado desde: {path}")


class TabNetEnsemble:
    """
    Ensemble de múltiples modelos TabNet para mayor robustez
    """
    
    def __init__(self, n_models: int = 5, config=None):
        """
        Args:
            n_models: Número de modelos en el ensemble
            config: Configuración base
        """
        self.n_models = n_models
        self.config = config
        self.models = []
        
    def fit(self, X_train, y_train, **kwargs):
        """Entrena múltiples modelos con diferentes seeds"""
        logger.info(f"Entrenando ensemble de {self.n_models} modelos...")
        
        for i in range(self.n_models):
            logger.info(f"Entrenando modelo {i+1}/{self.n_models}")
            model = TabNetClassifier(self.config)
            if TORCH_AVAILABLE:
                torch.manual_seed(42 + i)
            np.random.seed(42 + i)
            model.fit(X_train, y_train, **kwargs)
            self.models.append(model)
        
        logger.info("Ensemble entrenado completamente")
    
    def predict_proba(self, X):
        """Predice promediando las probabilidades de todos los modelos"""
        predictions = np.array([model.predict_proba(X) for model in self.models])
        return predictions.mean(axis=0)
    
    def predict(self, X):
        """Predice usando votación por mayoría"""
        proba = self.predict_proba(X)
        return (proba > 0.5).astype(int)
    
    def get_feature_importances(self):
        """Promedia las importancias de todos los modelos"""
        importances = np.array([
            model.feature_importances_ for model in self.models
        ])
        return importances.mean(axis=0)


def evaluate_tabnet(
    model: TabNetClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> Dict:
    """
    Evalúa un modelo TabNet
    
    Args:
        model: Modelo entrenado
        X_test: Features de test
        y_test: Target de test
        
    Returns:
        Diccionario con métricas
    """
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score,
        f1_score, confusion_matrix
    )
    
    metrics = {
        'auc': roc_auc_score(y_test, y_pred_proba),
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'confusion_matrix': confusion_matrix(y_test, y_pred)
    }
    
    return metrics