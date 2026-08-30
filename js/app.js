/**
 * app.js
 * Universal, high-performance portfolio script for Manuel Verdejo García.
 * Runs seamlessly on both web servers and local file:// protocols.
 */

(function() {
    'use strict';

    // 1. Centralized Projects Data (ES & EN)
    const projectsData = {
        es: [
            {
                "id": 0,
                "title": "EDA Master PRO",
                "description": "Suite integral de Análisis Exploratorio de Datos (EDA) y AutoML que se ejecuta totalmente en el navegador. Transforma datos crudos en insights accionables y modelos predictivos sin escribir código.",
                "technologies": ["JavaScript (ES6+)", "Vega-Lite", "Arquero", "Plotly", "Web Workers"],
                "category": "Data Analysis & AutoML",
                "details": "Plataforma 'No-Code' de análisis avanzado con procesamiento Client-Side (privacidad total). Incluye limpieza de datos inteligente (MICE, Fuzzy Matching), tests estadísticos automatizados (ANOVA, Tukey, Chi²), Machine Learning supervisado y no supervisado (Clustering, Regresión, Árboles de Decisión), análisis de series temporales (Prophet Lite) y generador de código Python para producción.",
                "github": "EDA Master Pro.zip",
                "demo": ""
            },
            {
                "id": 1,
                "title": "Predicción de Precio de Vivienda",
                "description": "Comparador de modelos de regresión de alto rendimiento (California Housing). Evalúa múltiples algoritmos con análisis de importancia de características y visualización de errores.",
                "technologies": ["Python", "ML", "Sklearn", "XGBoost", "Random Forest"],
                "category": "Modelos Predictivos y ML",
                "details": "Comparador de modelos de regresión de alto rendimiento (California Housing). Evalúa múltiples algoritmos como Random Forest, XGBoost, LightGBM, y SVR. Incluye análisis de importancia de características y visualización de errores.",
                "github": "IA_Predicción_Precio_Vivienda.zip",
                "demo": ""
            },
            {
                "id": 2,
                "title": "Predicción de Ventas de una Empresa",
                "description": "Pipeline avanzado de forecasting de series de tiempo con modelos híbridos Prophet y XGBoost, interpretabilidad SHAP y diagnóstico con statsmodels.",
                "technologies": ["Python", "ML", "XGBoost", "Prophet", "SHAP", "Statsmodels"],
                "category": "Modelos Predictivos y ML",
                "details": "Pipeline avanzado de forecasting de series de tiempo. Combina modelos híbridos: Prophet para tendencias y estacionalidad, y XGBoost para características exógenas. Ofrece interpretabilidad de predicciones con SHAP y diagnóstico de series con statsmodels.",
                "github": "IA_Predicción_Ventas.zip",
                "demo": ""
            },
            {
                "id": 3,
                "title": "Sistema de Scoring Crediticio",
                "description": "Sistema avanzado de evaluación crediticia con arquitectura híbrida y técnicas de Explainable AI (SHAP, LIME).",
                "technologies": ["Python", "ML", "XAI", "XGBoost", "Logistic Regression", "LightGBM", "SHAP", "LIME"],
                "category": "Modelos Predictivos y ML",
                "details": "Sistema avanzado de evaluación crediticia con arquitectura híbrida (Logistic Regression, XGBoost, LightGBM) y técnicas de Explainable AI (SHAP, LIME). Incluye ingeniería de características, calibración, simulación Monte Carlo y métricas de fairness.",
                "github": "Sistema de Scoring Crediticio.zip",
                "demo": ""
            },
            {
                "id": 4,
                "title": "Recomendación de Películas",
                "description": "Sistema de recomendación híbrido con filtrado colaborativo avanzado (Surprise SVD/KNN) y basado en contenido (Scikit-learn TF-IDF).",
                "technologies": ["Python", "ML", "NLP", "Scikit-learn", "Surprise", "TF-IDF", "RandomizedSearchCV"],
                "category": "Modelos Predictivos y ML",
                "details": "Sistema de recomendación híbrido. Implementa filtrado colaborativo avanzado (Surprise SVD/KNN) y basado en contenido (Scikit-learn TF-IDF). Incluye RandomizedSearchCV para optimización y un motor robusto para la solución del problema de Cold Start.",
                "github": "IA_Recomendación_Películas.zip",
                "demo": ""
            },
            {
                "id": 5,
                "title": "Detección de Sentimiento en Reviews",
                "description": "Sistema de Análisis de Sentimientos y Minería de Opiniones (ABSA) con Voting Classifier potenciado por técnicas de Orientación Semántica.",
                "technologies": ["Python", "ML", "NLP", "Scikit-learn", "NLTK", "SVC", "MultinomialNB"],
                "category": "Modelos Predictivos y ML",
                "details": "Sistema de Análisis de Sentimientos y Minería de Opiniones (ABSA). Utiliza un Voting Classifier (Scikit-learn SVC/MultinomialNB) potenciado por técnicas de Orientación Semántica (NLTK) para clasificar sentimientos y detectar comparaciones en textos.",
                "github": "IA_Detector_Reviews.zip",
                "demo": ""
            },
            {
                "id": 6,
                "title": "Modelo de Dinámica Neuronal Caótica",
                "description": "Modelo generativo de sistemas dinámicos caóticos con arquitectura híbrida Autoencoder + Neural ODE implementada con JAX.",
                "technologies": ["Python", "Deep Learning", "JAX", "Neural ODEs", "XAI", "Diffrax"],
                "category": "Deep Learning",
                "details": "Modelo generativo de sistemas dinámicos caóticos (Lorenz, Rössler). Arquitectura híbrida (Autoencoder + Neural ODE) implementada con JAX y Diffrax para simulación de física diferenciable. Utiliza jax.vmap para paralelización masiva, logrando una compresión del 87% y preservando propiedades caóticas (Exponente de Lyapunov).",
                "github": "Sistemas caóticos de dinámica neuronal.zip",
                "demo": ""
            },
            {
                "id": 7,
                "title": "Redes Neuronales Aceleradas en GPU",
                "description": "Plataforma modular de Deep Learning no supervisado con aceleración GPU para clustering, reducción de dimensionalidad y detección de anomalías.",
                "technologies": ["Python", "Deep Learning", "GPU", "Autoencoders", "UMAP", "HDBSCAN"],
                "category": "Deep Learning",
                "details": "Plataforma modular de Deep Learning no supervisado con aceleración GPU. Combina Autoencoders contrastivos, UMAP y HDBSCAN para clustering, reducción de dimensionalidad y detección de anomalías en datos multimodales.",
                "github": "DeepLearning_GPU.zip",
                "demo": ""
            },
            {
                "id": 8,
                "title": "Modelo Double Debiased Machine Learning",
                "description": "Framework avanzado de Inferencia Causal con Double Machine Learning para estimación ortogonalizada de efectos causales.",
                "technologies": ["Python", "ML", "Causal Inference", "DoubleML", "EconML", "Scikit-learn"],
                "category": "Inferencia Causal y XAI",
                "details": "Framework avanzado de Inferencia Causal. Implementa Double Machine Learning (DML) con doubleml y EconML para la estimación ortogonalizada de efectos causales (PLR, PLIV) y la inferencia de Efectos de Tratamiento Heterogéneos (CATE), incluyendo validación asintótica (Monte Carlo) y modelos de scikit-learn como estimadores auxiliares.",
                "github": "DoubleDebiased.zip",
                "demo": ""
            },
            {
                "id": 9,
                "title": "Explainable AI (XAI) – Interpretabilidad",
                "description": "Pipeline completo de IA Confiable (TAI) para auditoría de modelos caja negra con explicabilidad local, contrafactuales y auditoría de sesgos.",
                "technologies": ["Python", "ML", "XAI", "SHAP", "LIME", "DiCE", "TabNet", "React", "Recharts", "ReportLab"],
                "category": "Inferencia Causal y XAI",
                "details": "Pipeline completo de IA Confiable (TAI) para auditoría de modelos caja negra (TabNet). Implementa explicabilidad local con SHAP y LIME, genera contrafactuales con DiCE y realiza auditoría de sesgos (Fairness). El resultado se consolida en un dashboard interactivo (React/Recharts) y un reporte ejecutivo en PDF (reportlab).",
                "github": "Xai.zip",
                "demo": ""
            },
            {
                "id": 10,
                "title": "Pipeline MLOps para Despliegue de Modelos",
                "description": "Pipeline completo de IA Confiable (TAI) y XAI para auditoría de modelos críticos en entornos de salud.",
                "technologies": ["Python", "ML", "MLOps", "XAI", "SHAP", "LIME", "DiCE", "TabNet", "React", "Recharts"],
                "category": "Inferencia Causal y XAI",
                "details": "Pipeline completo de IA Confiable (TAI) y XAI para auditoría de un modelo de caja negra (TabNet) en un entorno crítico de Salud (MIMIC-IV). Implementa explicabilidad local con SHAP y LIME, genera contrafactuales con DiCE, y realiza una auditoría de sesgos (Fairness). Los resultados se consolidan en un Dashboard Interactivo (React/Recharts) y un Reporte Ejecutivo profesional en PDF (reportlab).",
                "github": "mlops.zip",
                "demo": ""
            },
            {
                "id": 11,
                "title": "Manifold Learning y Clustering de Densidad",
                "description": "Pipeline completo de análisis no supervisado con técnicas de reducción de dimensionalidad y clustering por densidad.",
                "technologies": ["Python", "ML", "MLOps", "UMAP", "PCA", "HDBSCAN", "Spectral Clustering", "Plotly"],
                "category": "Deep Learning",
                "details": "Pipeline completo de análisis no supervisado. Aplica técnicas de Reducción de Dimensionalidad (Manifold Learning: UMAP, PCA) y Clustering por Densidad (HDBSCAN, Spectral Clustering), con validación robusta y visualización 3D interactiva (Plotly).",
                "github": "Manifold_Cluster_Densidad.zip",
                "demo": ""
            },
            {
                "id": 12,
                "title": "Simulador de Ecosistema Artificial",
                "description": "Motor de simulación ecológica con pathfinding A*, genética evolutiva y ciclos estacionales en un entorno 2D animado.",
                "technologies": ["Python", "Simulation", "Pathfinding", "Genetic Algorithms"],
                "category": "Simulación y Modelado Artificial",
                "details": "Motor de simulación ecológica con pathfinding A*, genética evolutiva y ciclos estacionales. Reproduce dinámicas entre especies, plantas y enfermedades en un entorno 2D animado con ecosistemas autoadaptativos.",
                "github": "Simulador_Ecosistema.zip",
                "demo": ""
            },
            {
                "id": 13,
                "title": "Modelo Evolutivo de Civilización",
                "description": "Simulador procedimental de civilizaciones con clima dinámico, geología, diplomacia, migración y evolución tecnológica.",
                "technologies": ["Python", "Simulation", "Procedural Generation"],
                "category": "Simulación y Modelado Artificial",
                "details": "Simulador procedimental de civilizaciones con clima dinámico, geología, diplomacia, migración, evolución tecnológica y ecosistemas vivos. Modela interacciones complejas entre economía, cultura y medio ambiente.",
                "github": "Civilización.zip",
                "demo": ""
            },
            {
                "id": 14,
                "title": "Análisis de ventas de BMW",
                "description": "Análisis integral de ventas BMW (2010–2024) combinando estadística descriptiva, clustering, PCA y regresión.",
                "technologies": ["Python", "Analysis", "PCA", "Clustering", "Regression"],
                "category": "Análisis Estadístico y Multivariante",
                "details": "Análisis integral de ventas BMW (2010–2024) combinando estadística descriptiva, clustering, PCA y regresión. Incluye visualización avanzada y detección automática de outliers para optimizar estrategias de mercado.",
                "github": "BMW_DataAnalysis.zip",
                "demo": ""
            },
            {
                "id": 15,
                "title": "Informe de Análisis ACP",
                "description": "Análisis de Componentes Principales para el Proyecto Teno.",
                "technologies": ["R", "PCA", "Clustering"],
                "category": "Análisis Estadístico y Multivariante",
                "details": "Análisis de Componentes Principales (ACP) - Proyecto Teno. Informe detallado de análisis multivariante.",
                "github": "ACP Teno.pdf",
                "demo": ""
            },
            {
                "id": 16,
                "title": "Informe de Análisis Clustering",
                "description": "Análisis de Clustering para el Proyecto Teno.",
                "technologies": ["R", "PCA", "Clustering"],
                "category": "Análisis Estadístico y Multivariante",
                "details": "Análisis de Clustering - Proyecto Teno. Informe detallado de técnicas de agrupamiento.",
                "github": "Clúster Teno.pdf",
                "demo": ""
            },
            {
                "id": 17,
                "title": "Informe de Regresión Lineal",
                "description": "Análisis de Regresión Lineal para el dataset de Ríos de Nueva York.",
                "technologies": ["R", "Regression", "Clustering"],
                "category": "Análisis Estadístico y Multivariante",
                "details": "Regresión Lineal y Clustering – Análisis Ríos Nueva York. Informe de regresión lineal aplicada a datos ambientales.",
                "github": "Regresión Lineal Ríos Nueva York.pdf",
                "demo": ""
            },
            {
                "id": 18,
                "title": "Informe de Análisis Clustering",
                "description": "Análisis de Clustering para el dataset de Ríos de Nueva York.",
                "technologies": ["R", "Regression", "Clustering"],
                "category": "Análisis Estadístico y Multivariante",
                "details": "Regresión Lineal y Clustering – Análisis Ríos Nueva York. Informe de análisis cluster aplicado a datos ambientales.",
                "github": "Clúster Ríos Nueva York.pdf",
                "demo": ""
            },
            {
                "id": 19,
                "title": "Dashboard Fútbol Internacional",
                "description": "Dashboard interactivo en Power BI para análisis de estadísticas de fútbol internacional.",
                "technologies": ["Power BI", "BI", "DAX"],
                "category": "Business Intelligence",
                "details": "Dashboard interactivo en Power BI para visualización y análisis de datos de fútbol internacional con métricas avanzadas.",
                "github": "FutbolInternacional.pbix",
                "demo": ""
            },
            {
                "id": 20,
                "title": "Dashboard Análisis de Libros",
                "description": "Dashboard interactivo en Power BI para análisis de datos de libros y lectura.",
                "technologies": ["Power BI", "BI", "DAX"],
                "category": "Business Intelligence",
                "details": "Dashboard interactivo en Power BI para análisis de tendencias de lectura, popularidad de libros y métricas literarias.",
                "github": "Libros.pbix",
                "demo": ""
            },
            {
                "id": 21,
                "title": "Modelado LOESS, Clustering y PCA",
                "description": "Script de R para modelado LOESS, técnicas de clustering y análisis de componentes principales.",
                "technologies": ["R", "Statistics", "LOESS", "Bootstrap", "PCA", "Clustering"],
                "category": "Análisis Estadístico y Multivariante",
                "details": "Script de análisis estadístico en R que implementa modelado LOESS, clustering y PCA para análisis de datos complejos.",
                "github": "modelado_loess_clustering_pca.R",
                "demo": ""
            },
            {
                "id": 22,
                "title": "Regresión LOESS, Bootstrap y PCA",
                "description": "Script de R para regresión LOESS, muestreo Bootstrap y análisis de componentes principales.",
                "technologies": ["R", "Statistics", "LOESS", "Bootstrap", "PCA"],
                "category": "Análisis Estadístico y Multivariante",
                "details": "Script de análisis estadístico en R que combina regresión LOESS, técnicas de Bootstrap y PCA para inferencia robusta.",
                "github": "regresion_loess_bootstrap_pca.R",
                "demo": ""
            },
            {
                "id": 23,
                "title": "Algoritmos de Optimización I",
                "description": "Implementación de algoritmos de optimización de rutas en Python.",
                "technologies": ["Python", "Optimization"],
                "category": "Optimización",
                "details": "Script de Python con implementación de algoritmos de optimización avanzados para resolver problemas matemáticos complejos.",
                "github": "Optimización.py",
                "demo": ""
            },
            {
                "id": 24,
                "title": "Algoritmos de Optimización II",
                "description": "Segunda parte de implementación de algoritmos de optimización de rutas en Python.",
                "technologies": ["Python", "Optimization"],
                "category": "Optimización",
                "details": "Script de Python con implementación adicional de algoritmos de optimización para problemas avanzados.",
                "github": "Optimización2.py",
                "demo": ""
            }
        ],
        en: [
            {
                "id": 0,
                "title": "EDA Master PRO",
                "description": "Comprehensive Exploratory Data Analysis (EDA) and AutoML suite running entirely in the browser. Transforms raw data into actionable insights and predictive models without writing code.",
                "technologies": ["JavaScript (ES6+)", "Vega-Lite", "Arquero", "Plotly", "Web Workers"],
                "category": "Data Analysis & AutoML",
                "details": "Advanced 'No-Code' analysis platform featuring Client-Side processing (ensuring total privacy). Includes intelligent data cleaning (MICE, Fuzzy Matching), automated statistical tests (ANOVA, Tukey, Chi²), supervised and unsupervised Machine Learning (Clustering, Regression, Decision Trees), time series analysis (Prophet Lite), and a Python code generator for production.",
                "github": "EDA Master Pro.zip",
                "demo": ""
            },
            {
                "id": 1,
                "title": "House Price Prediction",
                "description": "High-performance regression model comparator (California Housing). Evaluates multiple algorithms with feature importance analysis and error visualization.",
                "technologies": ["Python", "ML", "Sklearn", "XGBoost", "Random Forest"],
                "category": "Modelos Predictivos y ML",
                "details": "High-performance regression model comparator (California Housing). Evaluates multiple algorithms such as Random Forest, XGBoost, LightGBM, and SVR. Includes feature importance analysis and error visualization.",
                "github": "IA_Predicción_Precio_Vivienda.zip",
                "demo": ""
            },
            {
                "id": 2,
                "title": "Company Sales Forecasting",
                "description": "Advanced time series forecasting pipeline with hybrid Prophet and XGBoost models, SHAP interpretability and diagnostics with statsmodels.",
                "technologies": ["Python", "ML", "XGBoost", "Prophet", "SHAP", "Statsmodels"],
                "category": "Modelos Predictivos y ML",
                "details": "Advanced time series forecasting pipeline. Combines hybrid models: Prophet for trends and seasonality, and XGBoost for exogenous features. Offers prediction interpretability with SHAP and time series diagnostics with statsmodels.",
                "github": "IA_Predicción_Ventas.zip",
                "demo": ""
            },
            {
                "id": 3,
                "title": "Credit Scoring System",
                "description": "Advanced credit evaluation system with hybrid architecture and Explainable AI techniques (SHAP, LIME).",
                "technologies": ["Python", "ML", "XAI", "XGBoost", "Logistic Regression", "LightGBM", "SHAP", "LIME"],
                "category": "Modelos Predictivos y ML",
                "details": "Advanced credit evaluation system with hybrid architecture (Logistic Regression, XGBoost, LightGBM) and Explainable AI techniques (SHAP, LIME). Includes feature engineering, calibration, Monte Carlo simulation and fairness metrics.",
                "github": "Sistema de Scoring Crediticio.zip",
                "demo": ""
            },
            {
                "id": 4,
                "title": "Movie Recommendation System",
                "description": "Hybrid recommendation system with advanced collaborative filtering (Surprise SVD/KNN) and content-based filtering (Scikit-learn TF-IDF).",
                "technologies": ["Python", "ML", "NLP", "Scikit-learn", "Surprise", "TF-IDF", "RandomizedSearchCV"],
                "category": "Modelos Predictivos y ML",
                "details": "Hybrid recommendation system. Implements advanced collaborative filtering (Surprise SVD/KNN) and content-based filtering (Scikit-learn TF-IDF). Includes RandomizedSearchCV for optimization and a robust engine for the Cold Start problem solution.",
                "github": "IA_Recomendación_Películas.zip",
                "demo": ""
            },
            {
                "id": 5,
                "title": "Review Sentiment Detection",
                "description": "Opinion Mining and Sentiment Analysis System (ABSA) with Voting Classifier enhanced by Semantic Orientation techniques.",
                "technologies": ["Python", "ML", "NLP", "Scikit-learn", "NLTK", "SVC", "MultinomialNB"],
                "category": "Modelos Predictivos y ML",
                "details": "Opinion Mining and Sentiment Analysis System (ABSA). Uses a Voting Classifier (Scikit-learn SVC/MultinomialNB) enhanced by Semantic Orientation techniques (NLTK) to classify sentiments and detect comparisons in texts.",
                "github": "IA_Detector_Reviews.zip",
                "demo": ""
            },
            {
                "id": 6,
                "title": "Chaotic Neural Dynamics Model",
                "description": "Generative model of chaotic dynamic systems with hybrid Autoencoder + Neural ODE architecture implemented in JAX.",
                "technologies": ["Python", "Deep Learning", "JAX", "Neural ODEs", "XAI", "Diffrax"],
                "category": "Deep Learning",
                "details": "Generative model of chaotic dynamic systems (Lorenz, Rössler). Hybrid architecture (Autoencoder + Neural ODE) implemented with JAX and Diffrax for differentiable physics simulation. Uses jax.vmap for massive parallelization, achieving 87% compression while preserving chaotic properties (Lyapunov Exponent).",
                "github": "Sistemas caóticos de dinámica neuronal.zip",
                "demo": ""
            },
            {
                "id": 7,
                "title": "GPU Accelerated Neural Networks",
                "description": "Modular unsupervised Deep Learning platform with GPU acceleration for clustering, dimensionality reduction and anomaly detection.",
                "technologies": ["Python", "Deep Learning", "GPU", "Autoencoders", "UMAP", "HDBSCAN"],
                "category": "Deep Learning",
                "details": "Modular unsupervised Deep Learning platform with GPU acceleration. Combines contrastive Autoencoders, UMAP and HDBSCAN for clustering, dimensionality reduction and anomaly detection in multimodal data.",
                "github": "DeepLearning_GPU.zip",
                "demo": ""
            },
            {
                "id": 8,
                "title": "Double Debiased Machine Learning",
                "description": "Advanced Causal Inference framework with Double Machine Learning for orthogonalized causal effect estimation.",
                "technologies": ["Python", "ML", "Causal Inference", "DoubleML", "EconML", "Scikit-learn"],
                "category": "Inferencia Causal y XAI",
                "details": "Advanced Causal Inference framework. Implements Double Machine Learning (DML) with doubleml and EconML for orthogonalized causal effect estimation (PLR, PLIV) and Heterogeneous Treatment Effect (CATE) inference, including asymptotic validation (Monte Carlo) and scikit-learn models as auxiliary estimators.",
                "github": "DoubleDebiased.zip",
                "demo": ""
            },
            {
                "id": 9,
                "title": "Explainable AI (XAI) – Interpretability",
                "description": "Comprehensive Trustworthy AI (TAI) pipeline for auditing black-box models with local explainability, counterfactuals and fairness auditing.",
                "technologies": ["Python", "ML", "XAI", "SHAP", "LIME", "DiCE", "TabNet", "React", "Recharts", "ReportLab"],
                "category": "Inferencia Causal y XAI",
                "details": "Comprehensive Trustworthy AI (TAI) pipeline for black-box model auditing (TabNet). Implements local explainability with SHAP and LIME, generates counterfactuals with DiCE and conducts fairness audits. Results are consolidated into an interactive dashboard (React/Recharts) and an executive PDF report (reportlab).",
                "github": "Xai.zip",
                "demo": ""
            },
            {
                "id": 10,
                "title": "MLOps Pipeline for Model Deployment",
                "description": "Complete Trustworthy AI (TAI) and XAI pipeline for critical healthcare model auditing.",
                "technologies": ["Python", "ML", "MLOps", "XAI", "SHAP", "LIME", "DiCE", "TabNet", "React", "Recharts"],
                "category": "Inferencia Causal y XAI",
                "details": "Complete Trustworthy AI (TAI) and XAI pipeline for auditing a black-box model (TabNet) in a critical Healthcare setting (MIMIC-IV). Implements local explainability with SHAP and LIME, generates counterfactuals with DiCE, and performs fairness audits. Results are delivered via an Interactive Dashboard and an executive PDF report.",
                "github": "mlops.zip",
                "demo": ""
            },
            {
                "id": 11,
                "title": "Manifold Learning & Density Clustering",
                "description": "Unsupervised analysis pipeline with dimensionality reduction techniques and density clustering.",
                "technologies": ["Python", "ML", "MLOps", "UMAP", "PCA", "HDBSCAN", "Spectral Clustering", "Plotly"],
                "category": "Deep Learning",
                "details": "Unsupervised analysis pipeline. Applies Dimensionality Reduction techniques (Manifold Learning: UMAP, PCA) and Density Clustering (HDBSCAN, Spectral Clustering), with robust validation and interactive 3D visualization (Plotly).",
                "github": "Manifold_Cluster_Densidad.zip",
                "demo": ""
            },
            {
                "id": 12,
                "title": "Artificial Ecosystem Simulator",
                "description": "Ecological simulation engine featuring A* pathfinding, evolutionary genetics and seasonal cycles in an animated 2D environment.",
                "technologies": ["Python", "Simulation", "Pathfinding", "Genetic Algorithms"],
                "category": "Simulación y Modelado Artificial",
                "details": "Ecological simulation engine featuring A* pathfinding, evolutionary genetics and seasonal cycles. Replicates multi-species dynamics, vegetation growth and diseases in an animated 2D ecosystem with self-adaptive equilibrium.",
                "github": "Simulador_Ecosistema.zip",
                "demo": ""
            },
            {
                "id": 13,
                "title": "Civilization Evolutionary Model",
                "description": "Procedural civilization simulator with dynamic climate, geology, diplomacy, migration and technological evolution.",
                "technologies": ["Python", "Simulation", "Procedural Generation"],
                "category": "Simulación y Modelado Artificial",
                "details": "Procedural civilization simulator with dynamic climate, geology, diplomacy, migration, technological evolution and living ecosystems. Models complex interactions across economy, culture and geography.",
                "github": "Civilización.zip",
                "demo": ""
            },
            {
                "id": 14,
                "title": "BMW Sales Analysis",
                "description": "Comprehensive BMW sales analysis (2010–2024) combining descriptive statistics, clustering, PCA and regression.",
                "technologies": ["Python", "Analysis", "PCA", "Clustering", "Regression"],
                "category": "Análisis Estadístico y Multivariante",
                "details": "Comprehensive BMW sales analysis (2010–2024) combining descriptive statistics, clustering, PCA and regression. Features advanced visualization and automated outlier detection to optimize market strategies.",
                "github": "BMW_DataAnalysis.zip",
                "demo": ""
            },
            {
                "id": 15,
                "title": "PCA Analysis Report",
                "description": "Principal Component Analysis for the Teno Project dataset.",
                "technologies": ["R", "PCA", "Clustering"],
                "category": "Análisis Estadístico y Multivariante",
                "details": "Principal Component Analysis (PCA) - Teno Project. Detailed multivariate analysis report.",
                "github": "ACP Teno.pdf",
                "demo": ""
            },
            {
                "id": 16,
                "title": "Clustering Analysis Report",
                "description": "Clustering Analysis for the Teno Project dataset.",
                "technologies": ["R", "PCA", "Clustering"],
                "category": "Análisis Estadístico y Multivariante",
                "details": "Clustering Analysis - Teno Project. Detailed grouping and segmentation technical report.",
                "github": "Clúster Teno.pdf",
                "demo": ""
            },
            {
                "id": 17,
                "title": "Linear Regression Report",
                "description": "Linear Regression Analysis for the New York Rivers dataset.",
                "technologies": ["R", "Regression", "Clustering"],
                "category": "Análisis Estadístico y Multivariante",
                "details": "Linear Regression & Clustering – New York Rivers Analysis. Applied regression report on environmental metrics.",
                "github": "Regresión Lineal Ríos Nueva York.pdf",
                "demo": ""
            },
            {
                "id": 18,
                "title": "Clustering Analysis Report",
                "description": "Cluster Analysis for the New York Rivers environmental dataset.",
                "technologies": ["R", "Regression", "Clustering"],
                "category": "Análisis Estadístico y Multivariante",
                "details": "Cluster Analysis – New York Rivers Analysis. Detailed spatial cluster report on water monitoring metrics.",
                "github": "Clúster Ríos Nueva York.pdf",
                "demo": ""
            },
            {
                "id": 19,
                "title": "International Football Dashboard",
                "description": "Interactive Power BI dashboard for analyzing international football statistics.",
                "technologies": ["Power BI", "BI", "DAX"],
                "category": "Business Intelligence",
                "details": "Interactive Power BI dashboard for visual analytics and advanced DAX metric modeling on international soccer fixtures.",
                "github": "FutbolInternacional.pbix",
                "demo": ""
            },
            {
                "id": 20,
                "title": "Book Analysis Dashboard",
                "description": "Interactive Power BI dashboard for literary data, reading trends and sales metrics.",
                "technologies": ["Power BI", "BI", "DAX"],
                "category": "Business Intelligence",
                "details": "Interactive Power BI dashboard analyzing reading trends, book ratings and literary performance metrics.",
                "github": "Libros.pbix",
                "demo": ""
            },
            {
                "id": 21,
                "title": "LOESS Modeling, Clustering & PCA",
                "description": "R script implementing LOESS regression modeling, clustering and principal component analysis.",
                "technologies": ["R", "Statistics", "LOESS", "Bootstrap", "PCA", "Clustering"],
                "category": "Análisis Estadístico y Multivariante",
                "details": "Statistical analysis script in R applying LOESS non-parametric modeling, clustering and PCA for complex data sets.",
                "github": "modelado_loess_clustering_pca.R",
                "demo": ""
            },
            {
                "id": 22,
                "title": "LOESS Regression, Bootstrap & PCA",
                "description": "R script for robust inference using LOESS regression, Bootstrap sampling and PCA.",
                "technologies": ["R", "Statistics", "LOESS", "Bootstrap", "PCA"],
                "category": "Análisis Estadístico y Multivariante",
                "details": "Statistical analysis script in R combining LOESS regression, Bootstrap resampling and PCA for robust variance estimation.",
                "github": "regresion_loess_bootstrap_pca.R",
                "demo": ""
            },
            {
                "id": 23,
                "title": "Optimization Algorithms I",
                "description": "Python implementation of route and mathematical optimization algorithms.",
                "technologies": ["Python", "Optimization"],
                "category": "Optimización",
                "details": "Python script with advanced optimization algorithms to solve complex constrained mathematical routing problems.",
                "github": "Optimización.py",
                "demo": ""
            },
            {
                "id": 24,
                "title": "Optimization Algorithms II",
                "description": "Part two of advanced Python optimization algorithms for mathematical problems.",
                "technologies": ["Python", "Optimization"],
                "category": "Optimización",
                "details": "Python script implementing additional heuristic and non-linear optimization methods for engineering challenges.",
                "github": "Optimización2.py",
                "demo": ""
            }
        ]
    };

    // 2. Vector Field & Gradient Flow Canvas
    function initVectorField() {
        const canvas = document.getElementById('vector-field-bg');
        if (!canvas) return;

        const ctx = canvas.getContext('2d');
        let width, height;
        let animationFrameId;
        let isPaused = false;

        let mouse = { x: -1000, y: -1000, targetX: -1000, targetY: -1000, active: false };
        const spacing = 42;
        let cols, rows;
        let particles = [];
        const particleCount = 40;

        function resize() {
            width = canvas.width = window.innerWidth;
            height = canvas.height = window.innerHeight;
            cols = Math.ceil(width / spacing) + 1;
            rows = Math.ceil(height / spacing) + 1;

            particles = [];
            for (let i = 0; i < particleCount; i++) {
                particles.push({
                    x: Math.random() * width,
                    y: Math.random() * height,
                    vx: 0,
                    vy: 0,
                    speed: 0.8 + Math.random() * 0.9,
                    life: Math.random() * 100,
                    maxLife: 90 + Math.random() * 90
                });
            }
        }

        window.addEventListener('resize', resize);
        resize();

        window.addEventListener('mousemove', (e) => {
            mouse.targetX = e.clientX;
            mouse.targetY = e.clientY;
            mouse.active = true;
        });

        window.addEventListener('mouseleave', () => {
            mouse.active = false;
            mouse.targetX = -1000;
            mouse.targetY = -1000;
        });

        let time = 0;

        function draw() {
            if (isPaused) return;

            time += 0.007;
            mouse.x += (mouse.targetX - mouse.x) * 0.08;
            mouse.y += (mouse.targetY - mouse.y) * 0.08;

            ctx.clearRect(0, 0, width, height);

            const isDark = document.documentElement.getAttribute('data-theme') !== 'light';
            const baseColor = isDark ? 'rgba(234, 88, 12, ' : 'rgba(194, 65, 12, ';
            const activeColor = isDark ? 'rgba(251, 146, 60, ' : 'rgba(154, 52, 18, ';

            for (let i = 0; i < cols; i++) {
                for (let j = 0; j < rows; j++) {
                    const x = i * spacing;
                    const y = j * spacing;

                    let angle = Math.sin(x * 0.0032 + time * 0.35) * Math.cos(y * 0.0032 + time * 0.25) * Math.PI * 1.5;

                    let dx = mouse.x - x;
                    let dy = mouse.y - y;
                    let dist = Math.sqrt(dx * dx + dy * dy);
                    let influenceRadius = 240;

                    let alpha = isDark ? 0.085 : 0.065;
                    let strokeColor = `${baseColor}${alpha})`;
                    let lineLength = 11;

                    if (dist < influenceRadius && mouse.active) {
                        let factor = 1 - dist / influenceRadius;
                        let mouseAngle = Math.atan2(dy, dx) + Math.PI / 2;
                        angle = angle * (1 - factor) + mouseAngle * factor;
                        alpha = (isDark ? 0.09 : 0.07) + factor * (isDark ? 0.42 : 0.35);
                        strokeColor = `${activeColor}${alpha.toFixed(3)})`;
                        lineLength = 11 + factor * 7;
                    }

                    const vx = Math.cos(angle) * lineLength;
                    const vy = Math.sin(angle) * lineLength;

                    ctx.strokeStyle = strokeColor;
                    ctx.lineWidth = 1;
                    ctx.beginPath();
                    ctx.moveTo(x - vx * 0.5, y - vy * 0.5);
                    ctx.lineTo(x + vx * 0.5, y + vy * 0.5);
                    ctx.stroke();
                }
            }

            for (let i = 0; i < particles.length; i++) {
                let p = particles[i];
                p.life++;

                if (p.life > p.maxLife || p.x < 0 || p.x > width || p.y < 0 || p.y > height) {
                    p.x = Math.random() * width;
                    p.y = Math.random() * height;
                    p.life = 0;
                    p.maxLife = 80 + Math.random() * 100;
                }

                let angle = Math.sin(p.x * 0.0032 + time * 0.35) * Math.cos(p.y * 0.0032 + time * 0.25) * Math.PI * 1.5;
                let dx = mouse.x - p.x;
                let dy = mouse.y - p.y;
                let dist = Math.sqrt(dx * dx + dy * dy);

                if (dist < 200 && mouse.active) {
                    let factor = 1 - dist / 200;
                    let mouseAngle = Math.atan2(dy, dx) + Math.PI / 2;
                    angle = angle * (1 - factor) + mouseAngle * factor;
                }

                p.vx = Math.cos(angle) * p.speed;
                p.vy = Math.sin(angle) * p.speed;
                p.x += p.vx;
                p.y += p.vy;

                const progress = p.life / p.maxLife;
                const pAlpha = Math.sin(progress * Math.PI) * (isDark ? 0.35 : 0.28);

                ctx.fillStyle = `${activeColor}${pAlpha.toFixed(3)})`;
                ctx.beginPath();
                ctx.arc(p.x, p.y, 1.5, 0, Math.PI * 2);
                ctx.fill();
            }

            animationFrameId = requestAnimationFrame(draw);
        }

        document.addEventListener('visibilitychange', () => {
            if (document.hidden) {
                isPaused = true;
                if (animationFrameId) cancelAnimationFrame(animationFrameId);
            } else {
                isPaused = false;
                animationFrameId = requestAnimationFrame(draw);
            }
        });

        animationFrameId = requestAnimationFrame(draw);
    }

    // 3. Theme Toggle Controller
    function initThemeToggle() {
        const themeToggle = document.getElementById('theme-toggle');
        if (!themeToggle) return;

        const themeIcon = themeToggle.querySelector('.theme-icon');
        const html = document.documentElement;

        const savedTheme = localStorage.getItem('theme') || 'dark';
        html.setAttribute('data-theme', savedTheme);
        updateThemeUI(savedTheme);

        themeToggle.addEventListener('click', () => {
            const currentTheme = html.getAttribute('data-theme');
            const newTheme = currentTheme === 'dark' ? 'light' : 'dark';
            html.setAttribute('data-theme', newTheme);
            localStorage.setItem('theme', newTheme);
            updateThemeUI(newTheme);
        });

        function updateThemeUI(theme) {
            if (themeIcon) {
                themeIcon.textContent = theme === 'dark' ? '🌙' : '☀️';
            }
        }
    }

    // 4. Navbar Scroll & UI Helpers
    function initNavbarScroll() {
        const navbar = document.getElementById('navbar');
        if (!navbar) return;

        window.addEventListener('scroll', () => {
            if (window.scrollY > 40) {
                navbar.style.borderBottomColor = 'var(--border-default)';
                navbar.style.boxShadow = 'var(--shadow-sm)';
            } else {
                navbar.style.boxShadow = 'none';
            }
        });
    }

    function initBackToTop() {
        const backToTopBtn = document.getElementById('back-to-top');
        if (!backToTopBtn) return;

        window.addEventListener('scroll', () => {
            if (window.scrollY > 300) {
                backToTopBtn.classList.add('visible');
            } else {
                backToTopBtn.classList.remove('visible');
            }
        });

        backToTopBtn.addEventListener('click', () => {
            window.scrollTo({ top: 0, behavior: 'smooth' });
        });
    }

    function initSmoothScrolling() {
        document.querySelectorAll('a[href^="#"]').forEach(anchor => {
            anchor.addEventListener('click', function(e) {
                const targetId = this.getAttribute('href');
                if (targetId === '#') return;
                const target = document.querySelector(targetId);
                if (target) {
                    e.preventDefault();
                    target.scrollIntoView({ behavior: 'smooth', block: 'start' });
                }
            });
        });
    }

    // 5. Multi-Criteria Project Search & Dual View Engine
    function initProjectSearch(projects, lang) {
        const searchInput = document.getElementById('project-search');
        const domainFilterBtns = document.querySelectorAll('[data-filter-domain]');
        const techFilterBtns = document.querySelectorAll('[data-filter-tech]');
        const projectCount = document.getElementById('project-count');
        const projectGrid = document.getElementById('project-grid');
        const tableBody = document.getElementById('project-table-body');
        const viewGridBtn = document.getElementById('view-grid-btn');
        const viewTableBtn = document.getElementById('view-table-btn');
        const tableContainer = document.getElementById('project-table-container');

        if (!projectGrid || !projectCount) return;

        let currentDomainFilter = 'all';
        let currentTechFilter = 'all';
        let debounceTimer;

        const i18n = {
            es: {
                showing: (visible, total) => `Mostrando ${visible} de ${total} proyectos`,
                viewDetails: 'Ver Detalles',
                details: 'Detalles',
                codePdf: 'Código / PDF',
                download: 'Descargar',
                downloadCodeFile: 'Descargar Código / Archivo'
            },
            en: {
                showing: (visible, total) => `Showing ${visible} of ${total} projects`,
                viewDetails: 'View Details',
                details: 'Details',
                codePdf: 'Code / PDF',
                download: 'Download',
                downloadCodeFile: 'Download Code / File'
            }
        };

        const text = i18n[lang] || i18n.es;

        // View switcher
        if (viewGridBtn && viewTableBtn && tableContainer) {
            viewGridBtn.addEventListener('click', () => {
                viewGridBtn.classList.add('active');
                viewTableBtn.classList.remove('active');
                projectGrid.style.display = 'grid';
                tableContainer.style.display = 'none';
            });

            viewTableBtn.addEventListener('click', () => {
                viewTableBtn.classList.add('active');
                viewGridBtn.classList.remove('active');
                projectGrid.style.display = 'none';
                tableContainer.style.display = 'block';
            });
        }

        function renderProjects(filteredProjects) {
            projectGrid.innerHTML = '';
            if (tableBody) tableBody.innerHTML = '';

            filteredProjects.forEach(project => {
                // Render Card
                const card = document.createElement('article');
                card.className = 'project-card';
                card.innerHTML = `
                    <div class="project-card-category">${project.category}</div>
                    <h3 class="project-card-title">${project.title}</h3>
                    <p class="project-card-desc">${project.description}</p>
                    <div class="project-tag-list">
                        ${project.technologies.map(tech => `<span class="tag-item">${tech}</span>`).join('')}
                    </div>
                    <div class="project-card-actions">
                        <button class="btn btn-primary" data-project-id="${project.id}">
                            ${text.viewDetails}
                        </button>
                        <a href="${project.github}" class="btn btn-secondary" download>
                            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
                            ${text.codePdf}
                        </a>
                    </div>
                `;
                projectGrid.appendChild(card);

                // Render Table Row
                if (tableBody) {
                    const tr = document.createElement('tr');
                    tr.innerHTML = `
                        <td><span class="table-id-badge">#${String(project.id).padStart(2, '0')}</span></td>
                        <td>
                            <div class="table-proj-title">${project.title}</div>
                            <div class="table-proj-desc">${project.description}</div>
                        </td>
                        <td><span class="table-domain-tag">${project.category}</span></td>
                        <td>
                            <div style="display: flex; flex-wrap: wrap; gap: 0.3rem; max-width: 260px;">
                                ${project.technologies.slice(0, 3).map(tech => `<span class="tag-item" style="font-size: 0.7rem; padding: 0.1rem 0.4rem;">${tech}</span>`).join('')}
                                ${project.technologies.length > 3 ? `<span class="tag-item" style="font-size: 0.7rem; padding: 0.1rem 0.4rem;">+${project.technologies.length - 3}</span>` : ''}
                            </div>
                        </td>
                        <td>
                            <div class="table-actions">
                                <button class="btn btn-secondary" style="padding: 0.35rem 0.65rem; font-size: 0.78rem;" data-project-id="${project.id}">
                                    ${text.details}
                                </button>
                                <a href="${project.github}" class="btn btn-primary" style="padding: 0.35rem 0.65rem; font-size: 0.78rem;" download>
                                    ${text.download}
                                </a>
                            </div>
                        </td>
                    `;
                    tableBody.appendChild(tr);
                }
            });

            projectCount.textContent = text.showing(filteredProjects.length, projects.length);
        }

        renderProjects(projects);

        function filterProjects() {
            const searchTerm = (searchInput ? searchInput.value.toLowerCase().trim() : '');
            const filtered = projects.filter(project => {
                const matchesSearch = !searchTerm || 
                    project.title.toLowerCase().includes(searchTerm) ||
                    project.description.toLowerCase().includes(searchTerm) ||
                    (project.details && project.details.toLowerCase().includes(searchTerm)) ||
                    project.technologies.some(tech => tech.toLowerCase().includes(searchTerm)) ||
                    project.category.toLowerCase().includes(searchTerm);

                const matchesDomain = currentDomainFilter === 'all' || 
                    project.category.toLowerCase().includes(currentDomainFilter.toLowerCase()) ||
                    (currentDomainFilter === 'predictivos' && (project.category.includes('Predictivos') || project.category.includes('AutoML') || project.category.includes('Modelos'))) ||
                    (currentDomainFilter === 'deep-learning' && project.category.includes('Deep Learning')) ||
                    (currentDomainFilter === 'causal' && (project.category.includes('Causal') || project.category.includes('XAI'))) ||
                    (currentDomainFilter === 'bi' && project.category.includes('Business Intelligence')) ||
                    (currentDomainFilter === 'simulacion' && project.category.includes('Simulación')) ||
                    (currentDomainFilter === 'estadistica' && project.category.includes('Estadístico')) ||
                    (currentDomainFilter === 'optimizacion' && project.category.includes('Optimización'));

                const matchesTech = currentTechFilter === 'all' || 
                    project.technologies.some(t => {
                        const techLower = t.toLowerCase();
                        const filterLower = currentTechFilter.toLowerCase();
                        if (filterLower === 'python') return techLower.includes('python');
                        if (filterLower === 'power-bi') return techLower.includes('power bi') || techLower.includes('dax') || techLower.includes('bi');
                        if (filterLower === 'r') return techLower === 'r' || techLower.startsWith('r ');
                        if (filterLower === 'sql') return techLower.includes('sql');
                        if (filterLower === 'machine-learning') return techLower.includes('ml') || techLower.includes('machine learning') || techLower.includes('xgboost') || techLower.includes('sklearn');
                        if (filterLower === 'javascript') return techLower.includes('javascript') || techLower.includes('react') || techLower.includes('vega');
                        return techLower.includes(filterLower);
                    });

                return matchesSearch && matchesDomain && matchesTech;
            });

            renderProjects(filtered);
        }

        if (searchInput) {
            searchInput.addEventListener('input', () => {
                clearTimeout(debounceTimer);
                debounceTimer = setTimeout(filterProjects, 200);
            });
        }

        domainFilterBtns.forEach(btn => {
            btn.addEventListener('click', () => {
                domainFilterBtns.forEach(b => b.classList.remove('active'));
                btn.classList.add('active');
                currentDomainFilter = btn.dataset.filterDomain;
                filterProjects();
            });
        });

        techFilterBtns.forEach(btn => {
            btn.addEventListener('click', () => {
                techFilterBtns.forEach(b => b.classList.remove('active'));
                btn.classList.add('active');
                currentTechFilter = btn.dataset.filterTech;
                filterProjects();
            });
        });

        // Project Modal Event Delegation
        document.addEventListener('click', (e) => {
            const target = e.target.closest('[data-project-id]');
            if (target) {
                const id = parseInt(target.getAttribute('data-project-id'), 10);
                openProjectModal(id, projects, text);
            }
        });

        const modalCloseBtn = document.getElementById('modal-close');
        if (modalCloseBtn) modalCloseBtn.addEventListener('click', closeProjectModal);

        const projectModal = document.getElementById('project-modal');
        if (projectModal) {
            projectModal.addEventListener('click', (e) => {
                if (e.target.id === 'project-modal') closeProjectModal();
            });
        }

        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape') closeProjectModal();
        });
    }

    function openProjectModal(projectId, projects, text) {
        const project = projects.find(p => p.id === projectId);
        if (!project) return;

        const modal = document.getElementById('project-modal');
        const modalTitle = document.getElementById('modal-title');
        const modalContent = document.getElementById('modal-content');

        if (!modal || !modalTitle || !modalContent) return;

        modalTitle.textContent = project.title;
        modalContent.innerHTML = `
            <div class="project-card-category" style="margin-bottom: 0.8rem;">${project.category}</div>
            <div class="project-tag-list">
                ${project.technologies.map(tech => `<span class="tag-item">${tech}</span>`).join('')}
            </div>
            <p class="modal-desc">${project.details || project.description}</p>
            <div style="margin-top: 1.5rem; display: flex; gap: 0.75rem;">
                <a href="${project.github}" class="btn btn-primary" download>
                    ${text.downloadCodeFile}
                </a>
            </div>
        `;

        modal.style.display = 'block';
        document.body.style.overflow = 'hidden';
    }

    function closeProjectModal() {
        const modal = document.getElementById('project-modal');
        if (modal) {
            modal.style.display = 'none';
            document.body.style.overflow = 'auto';
        }
    }

    // 6. Certifications Accordion, Search & Fast PDF Previewer
    function initCertificates(lang) {
        const certSearchInput = document.getElementById('cert-search');
        const headers = document.querySelectorAll('.cert-header-btn');
        const certModal = document.getElementById('cert-modal');
        const certModalClose = document.getElementById('cert-modal-close');
        let debounceTimer;

        const i18n = {
            es: {
                openNewTab: 'Abrir en pestaña nueva',
                downloadPdf: 'Descargar PDF Oficial'
            },
            en: {
                openNewTab: 'Open in new tab',
                downloadPdf: 'Download Official PDF'
            }
        };

        const text = i18n[lang] || i18n.es;

        headers.forEach(header => {
            header.addEventListener('click', () => {
                const block = header.closest('.cert-category-block');
                if (!block) return;
                const isCurrentlyActive = block.classList.contains('active');
                block.classList.toggle('active', !isCurrentlyActive);
                header.setAttribute('aria-expanded', String(!isCurrentlyActive));
            });
        });

        if (certSearchInput) {
            certSearchInput.addEventListener('input', () => {
                clearTimeout(debounceTimer);
                debounceTimer = setTimeout(() => {
                    const query = certSearchInput.value.toLowerCase().trim();
                    const blocks = document.querySelectorAll('.cert-category-block');

                    blocks.forEach(block => {
                        const cards = block.querySelectorAll('.cert-download-card');
                        let visibleCount = 0;

                        cards.forEach(card => {
                            const title = card.textContent.toLowerCase();
                            if (!query || title.includes(query)) {
                                card.style.display = 'flex';
                                visibleCount++;
                            } else {
                                card.style.display = 'none';
                            }
                        });

                        if (query && visibleCount > 0) {
                            block.classList.add('active');
                        } else if (!query) {
                            block.classList.remove('active');
                        }
                    });
                }, 200);
            });
        }

        document.querySelectorAll('.cert-download-card').forEach(card => {
            card.addEventListener('click', (e) => {
                e.preventDefault();
                const pdfUrl = card.getAttribute('href');
                const title = card.querySelector('span') ? card.querySelector('span').textContent.trim() : pdfUrl;
                openCertModal(pdfUrl, title, text);
            });
        });

        if (certModalClose) certModalClose.addEventListener('click', closeCertModal);

        if (certModal) {
            certModal.addEventListener('click', (e) => {
                if (e.target.id === 'cert-modal') closeCertModal();
            });
        }

        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape') closeCertModal();
        });
    }

    function openCertModal(pdfUrl, certTitle, text) {
        const modal = document.getElementById('cert-modal');
        const titleElem = document.getElementById('cert-modal-title');
        const contentElem = document.getElementById('cert-modal-content');
        if (!modal || !titleElem || !contentElem) return;

        titleElem.textContent = certTitle;
        contentElem.innerHTML = `
            <div style="font-size: 0.85rem; color: var(--text-muted); margin-bottom: 0.75rem; word-break: break-all;">
                <strong style="color: var(--text-primary);">${certTitle}</strong>
            </div>
            <iframe class="cert-pdf-iframe" src="${pdfUrl}#toolbar=0&navpanes=0" title="${certTitle}" loading="lazy"></iframe>
            <div class="cert-modal-actions">
                <a href="${pdfUrl}" target="_blank" rel="noopener noreferrer" class="btn btn-secondary">
                    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><polyline points="15 3 21 3 21 9"/><line x1="10" y1="14" x2="21" y2="3"/></svg>
                    ${text.openNewTab}
                </a>
                <a href="${pdfUrl}" class="btn btn-primary" download>
                    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
                    ${text.downloadPdf}
                </a>
            </div>
        `;

        modal.style.display = 'block';
        document.body.style.overflow = 'hidden';
    }

    function closeCertModal() {
        const modal = document.getElementById('cert-modal');
        const contentElem = document.getElementById('cert-modal-content');
        if (modal) {
            modal.style.display = 'none';
            document.body.style.overflow = 'auto';
            if (contentElem) {
                const iframe = contentElem.querySelector('iframe');
                if (iframe) iframe.src = '';
                contentElem.innerHTML = '';
            }
        }
    }

    // Expose helpers globally if needed for inline event handlers
    window.openProjectModal = openProjectModal;
    window.closeProjectModal = closeProjectModal;
    window.openCertModal = openCertModal;
    window.closeCertModal = closeCertModal;

    // 7. Master Initialization
    document.addEventListener('DOMContentLoaded', () => {
        const currentLang = document.documentElement.getAttribute('data-current-lang') || 'es';
        const projects = projectsData[currentLang] || projectsData.es;

        initVectorField();
        initThemeToggle();
        initNavbarScroll();
        initBackToTop();
        initSmoothScrolling();

        initProjectSearch(projects, currentLang);
        initCertificates(currentLang);
    });

})();
