"""
Procesador de Datos MIMIC-IV para Predicción de Mortalidad
Feature Engineering Avanzado y Preprocesamiento
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import KNNImputer
from typing import Tuple, List, Dict
import logging

logger = logging.getLogger(__name__)


class MIMICDataProcessor:
    """Procesador avanzado de datos MIMIC-IV"""
    
    def __init__(self, config):
        self.config = config
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []
        self.protected_attributes = ['race', 'gender', 'insurance_type']
        
    def load_data(self) -> pd.DataFrame:
        """
        Carga datos MIMIC-IV
        
        Returns:
            DataFrame con datos crudos
        """
        logger.info("Cargando datos MIMIC-IV...")
        
        # En producción, esto cargaría desde la base de datos MIMIC-IV
        # Para este proyecto, simulamos datos realistas
        data = self._simulate_mimic_data()
        
        logger.info(f"Datos cargados: {data.shape}")
        return data
    
    def _simulate_mimic_data(self, n_samples: int = 10000, seed: int = 42) -> pd.DataFrame:
        """Simula datos realistas sintéticos con esquema tipo MIMIC-IV"""
        rng = np.random.default_rng(seed)
        
        data = pd.DataFrame({
            # Demografía
            'age': rng.normal(65, 15, n_samples).clip(18, 100),
            'gender': rng.choice(['M', 'F'], n_samples),
            'race': rng.choice(
                ['White', 'Black', 'Hispanic', 'Asian', 'Other'],
                n_samples,
                p=[0.6, 0.15, 0.15, 0.05, 0.05]
            ),
            
            # Signos vitales
            'heart_rate': rng.normal(85, 20, n_samples).clip(40, 200),
            'blood_pressure_systolic': rng.normal(130, 25, n_samples).clip(80, 220),
            'blood_pressure_diastolic': rng.normal(75, 15, n_samples).clip(40, 140),
            'respiratory_rate': rng.normal(18, 5, n_samples).clip(8, 40),
            'temperature': rng.normal(37.0, 1.0, n_samples).clip(35, 41),
            'oxygen_saturation': rng.normal(95, 5, n_samples).clip(70, 100),
            
            # Laboratorios
            'white_blood_cells': rng.normal(10, 5, n_samples).clip(2, 30),
            'hemoglobin': rng.normal(12, 2, n_samples).clip(6, 18),
            'platelets': rng.normal(200, 80, n_samples).clip(20, 500),
            'creatinine': rng.gamma(2, 0.5, n_samples).clip(0.5, 8),
            'bun': rng.gamma(3, 5, n_samples).clip(5, 100),
            'lactate': rng.gamma(2, 1, n_samples).clip(0.5, 15),
            'glucose': rng.normal(120, 40, n_samples).clip(50, 400),
            
            # Scores clínicos
            'sofa_score': rng.poisson(3, n_samples).clip(0, 15),
            'apache_ii_score': rng.poisson(15, n_samples).clip(0, 50),
            
            # Variables socioeconómicas (potenciales proxies)
            'insurance_type': rng.choice(
                ['Private', 'Medicare', 'Medicaid', 'Self-pay'],
                n_samples,
                p=[0.4, 0.35, 0.2, 0.05]
            ),
            'zipcode_median_income': rng.gamma(5, 10000, n_samples).clip(20000, 150000),
            
            # Admisión
            'admission_type': rng.choice(
                ['Emergency', 'Elective', 'Urgent'],
                n_samples,
                p=[0.6, 0.2, 0.2]
            ),
            'icu_los_days': rng.gamma(2, 2, n_samples).clip(0.5, 30),
        })
        
        # Generar target con relaciones realistas
        mortality_risk = (
            0.05 * (data['age'] - 65) / 15 +
            0.15 * (data['creatinine'] > 2) +
            0.12 * (data['lactate'] > 3) +
            0.10 * (data['oxygen_saturation'] < 90) +
            0.08 * (data['blood_pressure_systolic'] > 160) +
            0.10 * (data['sofa_score'] > 6) +
            0.08 * (data['apache_ii_score'] > 20) +
            0.05 * (data['race'] == 'Black') +
            0.03 * (data['race'] == 'Hispanic') -
            0.02 * (data['insurance_type'] == 'Private') +
            rng.normal(0, 0.1, n_samples)
        )
        
        data['mortality'] = (mortality_risk > np.percentile(mortality_risk, 70)).astype(int)
        
        # Introducir missing values realistas
        for col in ['creatinine', 'lactate', 'glucose', 'platelets']:
            missing_mask = rng.random(n_samples) < 0.1
            data.loc[missing_mask, col] = np.nan
        
        logger.info(f"Datos simulados: {data.shape}, Mortalidad: {data['mortality'].mean():.2%}")
        
        return data
    
    def engineer_features(self, data: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
        """
        Feature engineering avanzado
        """
        logger.info("Iniciando feature engineering...")
        rng = np.random.default_rng(seed)
        
        df = data.copy()
        
        # 1. Features derivados de signos vitales
        df['shock_index'] = df['heart_rate'] / df['blood_pressure_systolic']
        df['pulse_pressure'] = df['blood_pressure_systolic'] - df['blood_pressure_diastolic']
        df['map'] = df['blood_pressure_diastolic'] + df['pulse_pressure'] / 3
        
        # 2. Features de laboratorio combinados (no constantes)
        lactate_filled = df['lactate'].fillna(df['lactate'].median())
        df['anion_gap'] = (10.0 + 1.5 * lactate_filled + rng.normal(0, 1.2, len(df))).clip(4.0, 35.0)
        df['bun_creatinine_ratio'] = df['bun'] / (df['creatinine'] + 0.01)
        
        # 3. Categorización de edad
        df['age_group'] = pd.cut(
            df['age'],
            bins=[0, 40, 60, 75, 100],
            labels=['young', 'middle_aged', 'elderly', 'very_elderly']
        )
        
        # 4. Flags de valores críticos
        df['critical_oxygen'] = (df['oxygen_saturation'] < 90).astype(int)
        df['critical_bp'] = (df['blood_pressure_systolic'] > 180).astype(int)
        df['critical_hr'] = ((df['heart_rate'] < 50) | (df['heart_rate'] > 120)).astype(int)
        df['elevated_lactate'] = (df['lactate'] > 2).astype(int)
        df['aki_risk'] = (df['creatinine'] > 1.5).astype(int)
        
        # 5. Interacciones importantes
        df['age_x_sofa'] = df['age'] * df['sofa_score'] / 100
        df['lactate_x_creatinine'] = df['lactate'] * df['creatinine']
        
        # 6. Features temporales (reproducibles)
        df['hour_of_admission'] = rng.integers(0, 24, len(df))
        df['night_admission'] = ((df['hour_of_admission'] >= 22) | (df['hour_of_admission'] <= 6)).astype(int)
        df['weekend_admission'] = rng.choice([0, 1], len(df), p=[0.7, 0.3])
        
        # 7. Encoding de variables categóricas
        categorical_cols = ['gender', 'race', 'insurance_type', 'admission_type', 'age_group']
        for col in categorical_cols:
            if col in df.columns:
                le = LabelEncoder()
                df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
        
        logger.info(f"Feature engineering completado. Features finales: {df.shape[1]}")
        
        return df
    
    def handle_missing_values(self, data: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Maneja valores faltantes con KNN Imputer ajustado solo en train cuando fit=True.
        """
        result = data.copy()
        numeric_cols = result.select_dtypes(include=[np.number]).columns
        if fit or not hasattr(self, 'imputer_') or self.imputer_ is None:
            self.imputer_ = KNNImputer(n_neighbors=5)
            self.imputer_cols_ = list(numeric_cols)
            if result[numeric_cols].isnull().sum().sum() > 0 or fit:
                result[numeric_cols] = self.imputer_.fit_transform(result[numeric_cols])
        else:
            if result[self.imputer_cols_].isnull().sum().sum() > 0:
                result[self.imputer_cols_] = self.imputer_.transform(result[self.imputer_cols_])
        return result
    
    def identify_protected_attributes(self, data: pd.DataFrame) -> List[str]:
        """
        Identifica atributos protegidos en el dataset sin duplicados.
        """
        protected = []
        for attr in self.protected_attributes:
            if attr in data.columns:
                protected.append(attr)
        encoded_protected = [col for col in data.columns if col.endswith('_encoded') and any(p in col for p in self.protected_attributes)]
        protected.extend(encoded_protected)
        protected = list(dict.fromkeys(protected))
        logger.info(f"Atributos protegidos identificados: {protected}")
        return protected
    
    def split_data(
        self,
        data: pd.DataFrame,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Divide datos en train/test antes de imputar y escalar para evitar data leakage.
        Conserva self.test_protected_df con atributos protegidos discretos sin escalar.
        """
        y = data['mortality']
        raw_protected_cols = [c for c in self.protected_attributes if c in data.columns]
        encoded_protected_cols = [f'{c}_encoded' for c in self.protected_attributes if f'{c}_encoded' in data.columns]
        self.raw_protected_df = data[raw_protected_cols].copy() if raw_protected_cols else pd.DataFrame(index=data.index)
        
        numeric_cols = data.drop('mortality', axis=1).select_dtypes(include=[np.number]).columns
        X_num = data[numeric_cols].copy()
        self.feature_names = list(X_num.columns)
        
        # Split estratificado PRIMERO (evita fuga estadística en imputación y escalado)
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X_num, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )
        
        # Guardar atributos protegidos sin escalar para Fairness / DiCE
        self.train_protected_df = data.loc[X_train_raw.index, raw_protected_cols + encoded_protected_cols].copy()
        self.test_protected_df = data.loc[X_test_raw.index, raw_protected_cols + encoded_protected_cols].copy()
        
        # Imputación fit en train, transform en test
        X_train_imp = self.handle_missing_values(X_train_raw, fit=True)
        X_test_imp = self.handle_missing_values(X_test_raw, fit=False)
        
        # Escalar solo columnas numéricas continuas no codificadas como protegidas
        self.scale_cols = [c for c in X_train_imp.columns if c not in encoded_protected_cols]
        X_train = X_train_imp.copy()
        X_test = X_test_imp.copy()
        if self.scale_cols:
            X_train[self.scale_cols] = self.scaler.fit_transform(X_train_imp[self.scale_cols])
            X_test[self.scale_cols] = self.scaler.transform(X_test_imp[self.scale_cols])
        
        logger.info(f"Train: {X_train.shape}, Test: {X_test.shape}")
        logger.info(f"Train mortality rate: {y_train.mean():.2%}")
        logger.info(f"Test mortality rate: {y_test.mean():.2%}")
        
        return X_train, X_test, y_train, y_test
    
    def get_feature_descriptions(self) -> Dict[str, str]:
        """Retorna descripciones de features para interpretabilidad"""
        descriptions = {
            'age': 'Edad del paciente en años',
            'heart_rate': 'Frecuencia cardíaca (latidos/min)',
            'blood_pressure_systolic': 'Presión arterial sistólica (mmHg)',
            'oxygen_saturation': 'Saturación de oxígeno (%)',
            'creatinine': 'Nivel de creatinina sérica (mg/dL)',
            'lactate': 'Nivel de lactato sérico (mmol/L)',
            'sofa_score': 'SOFA score (evaluación de fallo orgánico)',
            'apache_ii_score': 'APACHE II score (severidad de enfermedad)',
            'shock_index': 'Índice de shock (FC/PAS)',
            'critical_oxygen': 'Indicador de oxigenación crítica',
            'elevated_lactate': 'Indicador de lactato elevado'
        }
        return descriptions