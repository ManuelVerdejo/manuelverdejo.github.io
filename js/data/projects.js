/**
 * js/data/projects.js
 * Catálogo bilingüe (ES / EN) de los 27 proyectos del portafolio.
 */
(function () {
    'use strict';

    var REPO_BASE = 'https://github.com/ManuelVerdejo/manuelverdejo.github.io';

    window.PORTFOLIO_PROJECTS = {
        es: [
            {
                id: 0,
                featured: true,
                featuredRank: 6,
                caseStudy: {
                    impact: 'Carga CSV/Excel en memoria del navegador, limpia valores perdidos, lanza tests estadísticos y exporta el script en Python o el informe en PDF sin subir archivos fuera del equipo.'
                },
                title: 'EDA Master PRO',
                description: 'Aplicación web para abrir un CSV o Excel directamente en el navegador, limpiar nulos, lanzar contrastes estadísticos y ajustar modelos básicos sin enviar el archivo a ningún servidor.',
                overview: {
                    what: 'Herramienta de análisis exploratorio en cliente pensada para revisar tablas rápido sin abrir Python ni subir datos a la nube.',
                    how: 'Al cargar el archivo (o el conjunto de ejemplo incluido), varios Web Workers calculan estadísticas descriptivas, imputan nulos, detectan atípicos, ejecutan ANOVA o Chi-cuadrado, prueban regresiones o clustering y exportan el código Python equivalente o un PDF.',
                    stack: 'JavaScript (ES6+), PapaParse, Web Workers, Arquero, Vega-Lite, Plotly, jsPDF y HTML/CSS.'
                },
                technologies: ['JavaScript (ES6+)', 'Vega-Lite', 'Plotly', 'Arquero', 'PapaParse', 'Web Workers', 'jsPDF', 'HTML/CSS'],
                domain: 'predictive',
                category: 'Analítica de Datos y AutoML',
                details: 'Aplicación web client-side para analizar CSV y Excel en el navegador con Web Workers, Arquero, Vega-Lite, Plotly y exportación a Python o PDF.',
                githubUrl: REPO_BASE + '/tree/main/projects/eda-master-pro',
                demoUrl: 'projects/eda-master-pro/index.html',
                docsUrl: 'projects/eda-master-pro/Manual.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/00-eda-master-pro.svg',
                gallery: [
                    { src: 'assets/img/projects/00-eda-master-pro.svg', caption: 'Distribución de variables y curva de densidad KDE' }
                ]
            },
            {
                id: 1,
                title: 'Predicción de Precio de Vivienda',
                description: 'Comparativa en Python entre ocho regresores sobre los datos de vivienda de California. Incluye pipelines de escalado por validación cruzada, búsqueda en rejilla y análisis del tope en $500.001.',
                overview: {
                    what: 'Estudio práctico de regresión sobre distritos censales de California para ver hasta dónde llegan modelos lineales frente a métodos de gradiente y máquinas de soporte vectorial.',
                    how: 'La partición entre entrenamiento y test se hace antes de estandarizar variables (con modo --synthetic si no hay acceso externo). Se validan ocho modelos con K-Fold y se examina la distribución de residuos y la censura superior del conjunto.',
                    stack: 'Python, Pandas, NumPy, Scikit-learn, XGBoost, LightGBM, Matplotlib, Seaborn y pytest.'
                },
                technologies: ['Python', 'Scikit-learn', 'XGBoost', 'LightGBM', 'Pandas', 'Matplotlib', 'Seaborn', 'pytest'],
                domain: 'predictive',
                category: 'Modelos Predictivos y ML',
                details: 'Comparativa de ocho modelos de regresión sobre California Housing (y modo --synthetic offline) con Scikit-learn, XGBoost y LightGBM.',
                githubUrl: REPO_BASE + '/tree/main/projects/house-price-prediction',
                demoUrl: 'projects/house-price-prediction/demo.html',
                docsUrl: 'projects/house-price-prediction/Manual.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/01-house-price-prediction.svg',
                gallery: [
                    { src: 'assets/img/projects/01-house-price-prediction.svg', caption: 'Valor real frente a predicción (Gradient Boosting) y censura superior' }
                ]
            },
            {
                id: 2,
                title: 'Predicción de Ventas de una Empresa',
                description: 'Previsión de ventas diarias combinando la descomposición estacional de Prophet con un XGBoost que predice paso a paso usando sus propios rezagos, además de diagnóstico ACF/PACF.',
                overview: {
                    what: 'Proyecto de series temporales sobre ventas diarias entre 2022 y 2024 diseñado para capturar estacionalidad semanal, festivos, tendencia e inversión comercial.',
                    how: 'Fija los umbrales de atípicos con los datos de entrenamiento, construye rezagos, medias móviles y variables cíclicas de calendario, analiza autocorrelación en Statsmodels y alimenta de manera recursiva las predicciones de XGBoost para explicar luego la importancia de variables con SHAP.',
                    stack: 'Python, Prophet, XGBoost, Statsmodels, SHAP, Scikit-learn, Pandas, Matplotlib, Seaborn y pytest.'
                },
                technologies: ['Python', 'Prophet', 'XGBoost', 'Statsmodels', 'SHAP', 'Scikit-learn', 'Pandas', 'pytest', 'Matplotlib', 'Seaborn'],
                domain: 'predictive',
                category: 'Modelos Predictivos y ML',
                details: 'Modelo de demanda sobre serie diaria (2022-2024) con Prophet, XGBoost recursivo, ACF/PACF en Statsmodels y gráficos SHAP.',
                githubUrl: REPO_BASE + '/tree/main/projects/company-sales-forecasting',
                demoUrl: 'projects/company-sales-forecasting/demo.html',
                docsUrl: 'projects/company-sales-forecasting/Manual.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/02-company-sales-forecasting.svg',
                gallery: [
                    { src: 'assets/img/projects/02-company-sales-forecasting.svg', caption: 'Serie histórica y proyección comparada XGBoost vs. Prophet' }
                ]
            },
            {
                id: 3,
                caseStudy: {
                    impact: 'AUC de 0,8245 en test sobre una cartera simulada de 10.000 préstamos, calibración Platt y simulador de puntuación crediticia en navegador.'
                },
                title: 'Sistema de Scoring Crediticio',
                description: 'Evaluación de riesgo de crédito sobre 10.000 solicitudes simuladas. Compara un scorecard logístico con WOE/IV frente a XGBoost y LightGBM, calibra probabilidades y añade una simulación Monte Carlo de pérdidas.',
                overview: {
                    what: 'Modelo de riesgo bancario orientado a decidir aprobaciones de préstamos midiendo probabilidad de impago, pérdida esperada y estabilidad entre grupos.',
                    how: 'Divide los datos en 60/20/20, agrupa tramos con Weight of Evidence (WOE), compara scorecard logístico contra árboles potenciados y ensambles, calibra con ajuste Platt en validación y genera tanto explicaciones SHAP/LIME como un panel interactivo en HTML.',
                    stack: 'Python, Pandas, Scikit-learn, XGBoost, LightGBM, SHAP, LIME, Plotly, HTML/JavaScript y pytest.'
                },
                technologies: ['Python', 'Scikit-learn', 'XGBoost', 'LightGBM', 'SHAP', 'LIME', 'JavaScript', 'Plotly', 'pytest', 'Pandas', 'HTML/CSS'],
                domain: 'predictive',
                category: 'Modelos Predictivos y ML',
                details: 'Scorecard WOE/IV comparado con XGBoost y LightGBM sobre 10.000 solicitudes en partición 60/20/20, calibración Platt, Monte Carlo y dashboard HTML.',
                githubUrl: REPO_BASE + '/tree/main/projects/credit-scoring-system',
                demoUrl: 'projects/credit-scoring-system/credit_scoring_system.html',
                docsUrl: 'projects/credit-scoring-system/Bases_Matematicas.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/03-credit-scoring-system.svg',
                gallery: [
                    { src: 'assets/img/projects/03-credit-scoring-system.svg', caption: 'Curvas ROC del Scorecard logístico frente a árboles GBDT' }
                ]
            },
            {
                id: 4,
                title: 'Recomendación de Películas',
                description: 'Sistema recomendador en Python que mezcla filtrado colaborativo (TruncatedSVD e ítem-KNN por coseno) con similitud de contenido vía TF-IDF, reglas para usuarios nuevos y métricas nDCG@10.',
                overview: {
                    what: 'Programa de recomendación que ordena títulos aún no vistos buscando equilibrio entre acierto histórico y variedad de géneros.',
                    how: 'Combina descomposición en valores singulares (TruncatedSVD) sobre valoraciones con vectores TF-IDF de géneros y sinopsis. Ajusta el peso de mezcla en validación cruzada, reordena el listado para evitar repetición y evalúa con RMSE, Precision@10, Recall@10 y nDCG@10.',
                    stack: 'Python, Scikit-learn (TruncatedSVD, TfidfVectorizer), SciPy, Pandas, NumPy y pytest.'
                },
                technologies: ['Python', 'Scikit-learn', 'SciPy', 'Pandas', 'NumPy', 'NLP', 'pytest'],
                domain: 'predictive',
                category: 'Modelos Predictivos y ML',
                details: 'Recomendador híbrido en Scikit-learn (TruncatedSVD, item-KNN coseno y TF-IDF) con ajuste en CV, diversidad y métrica nDCG@10.',
                githubUrl: REPO_BASE + '/tree/main/projects/movie-recommendation-system',
                demoUrl: 'projects/movie-recommendation-system/demo.html',
                docsUrl: 'projects/movie-recommendation-system/Manual.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/04-movie-recommendation-system.svg',
                gallery: [
                    { src: 'assets/img/projects/04-movie-recommendation-system.svg', caption: 'Similitud latente SVD y ajuste de ponderación híbrida' }
                ]
            },
            {
                id: 5,
                title: 'Detección de Sentimiento en Reviews',
                description: 'Clasificador de reseñas con tratamiento explícito de negaciones delimitadas por puntuación y oraciones comparativas, entrenado mediante TF-IDF y votación suave entre SVC y MultinomialNB.',
                overview: {
                    what: 'Herramienta en Python para clasificar opiniones positivas y negativas sobre texto libre, con un modo sintético de pruebas para ejecutarse sin descargas externas.',
                    how: 'Normaliza texto UTF-8, añade etiquetas _NEG entre partículas negativas y signos de puntuación, calcula orientación semántica por palabras exactas y entrena un pipeline de TF-IDF junto a SVC y Naive Bayes multinomial.',
                    stack: 'Python, Scikit-learn (TfidfVectorizer, LinearSVC, MultinomialNB, VotingClassifier), NLTK y pytest.'
                },
                technologies: ['Python', 'Scikit-learn', 'NLTK', 'NLP', 'Machine Learning', 'pytest'],
                domain: 'predictive',
                category: 'Modelos Predictivos y ML',
                details: 'Clasificador de sentimiento en reseñas con alcance de negación por puntuación, TF-IDF y votación suave SVC + MultinomialNB.',
                githubUrl: REPO_BASE + '/tree/main/projects/review-sentiment-detection',
                demoUrl: 'projects/review-sentiment-detection/demo.html',
                docsUrl: 'projects/review-sentiment-detection/Manual.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/05-review-sentiment-detection.svg',
                gallery: [
                    { src: 'assets/img/projects/05-review-sentiment-detection.svg', caption: 'Distribución KDE de polaridad léxica e inversión por negación' }
                ]
            },
            {
                id: 6,
                caseStudy: {
                    impact: 'Aprende las ecuaciones continuas de Lorenz y Rössler en el espacio latente y comprueba que conserva exponentes de Lyapunov y cortes de Poincaré.'
                },
                title: 'Modelo de Dinámica Neuronal Caótica',
                description: 'Simulador físico-matemático que comprime trayectorias de Lorenz y Rössler con un autoencoder en Keras e integra su evolución continua mediante una Neural ODE en JAX y Diffrax.',
                overview: {
                    what: 'Trabajo de sistemas dinámicos donde una red neuronal aprende a reconstruir atractores caóticos sin que las trayectorias diverjan a corto plazo.',
                    how: 'Integra numéricamente los sistemas de Lorenz y Rössler, escala el conjunto usando solo estadísticas de entrenamiento, reduce la dimensión con un autoencoder y entrena en JAX/Diffrax una ecuación diferencial ordinaria en el espacio latente, midiendo error temporal, espectros de potencia y cortes de Poincaré.',
                    stack: 'Python, JAX, Diffrax, Equinox, Optax, TensorFlow/Keras, SciPy, Matplotlib, Seaborn, Plotly y pytest.'
                },
                technologies: ['Python', 'JAX', 'Diffrax', 'Equinox', 'Optax', 'TensorFlow', 'Deep Learning', 'Plotly', 'pytest', 'SciPy', 'Matplotlib'],
                domain: 'deep-learning',
                category: 'Deep Learning',
                details: 'Autoencoder (Keras) combinado con Neural ODE (JAX, Diffrax, Equinox) para atractores de Lorenz y Rössler con exponentes de Lyapunov y gráficos 3D.',
                githubUrl: REPO_BASE + '/tree/main/projects/chaotic-neural-dynamics',
                demoUrl: 'projects/chaotic-neural-dynamics/results/figures/interactive/dashboard.html',
                docsUrl: 'projects/chaotic-neural-dynamics/Manual.pdf',
                downloadUrl: '',
                thumbnail: 'projects/chaotic-neural-dynamics/results/figures/3d/multi_angle_attractor.png',
                gallery: [
                    { src: 'projects/chaotic-neural-dynamics/results/figures/2d/phase_portraits.png', caption: 'Retratos de fase 2D (Lorenz y Rössler)' },
                    { src: 'projects/chaotic-neural-dynamics/results/figures/3d/multi_angle_attractor.png', caption: 'Atractor caótico 3D multi-ángulo' },
                    { src: 'projects/chaotic-neural-dynamics/results/figures/animations/trajectory_growth.gif', caption: 'Evolución animada de trayectorias' },
                    { src: 'projects/chaotic-neural-dynamics/results/figures/analysis/error_evolution.png', caption: 'Crecimiento del error y horizonte de predictibilidad' }
                ]
            },
            {
                id: 7,
                title: 'Redes Neuronales Aceleradas en GPU',
                description: 'Autoencoder contrastivo en PyTorch con pérdida NT-Xent a dos vistas (más modo --no-dl en CPU) para proyectar datos sin etiquetas con UMAP, agrupar con HDBSCAN y marcar anomalías.',
                overview: {
                    what: 'Experimento de aprendizaje no supervisado para extraer representaciones compactas, separar grupos y señalar observaciones anómalas sin depender de etiquetas previas.',
                    how: 'Entrena en PyTorch un autoencoder contrastivo de doble vista sobre CUDA o CPU, reduce dimensionalidad con UMAP, t-SNE o PCA, estima número de grupos mediante eigengap espectral o HDBSCAN y detecta valores raros con Isolation Forest y LOF.',
                    stack: 'Python, PyTorch, Scikit-learn, SciPy, UMAP-learn, HDBSCAN, Plotly y pytest.'
                },
                technologies: ['Python', 'PyTorch', 'Deep Learning', 'UMAP', 'HDBSCAN', 'Scikit-learn', 'Plotly', 'pytest', 'SciPy'],
                domain: 'deep-learning',
                category: 'Deep Learning',
                details: 'Autoencoder contrastivo en PyTorch (con opción --no-dl en CPU), proyección UMAP, agrupación HDBSCAN y detección de anomalías.',
                githubUrl: REPO_BASE + '/tree/main/projects/gpu-deep-learning',
                demoUrl: 'projects/gpu-deep-learning/demo.html',
                docsUrl: 'projects/gpu-deep-learning/Manual.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/07-gpu-deep-learning.svg',
                gallery: [
                    { src: 'assets/img/projects/07-gpu-deep-learning.svg', caption: 'Proyección PCA del espacio latente contrastivo y outliers' }
                ]
            },
            {
                id: 8,
                title: 'Modelo Double Debiased Machine Learning',
                description: 'Implementación de inferencia causal en Python siguiendo Chernozhukov et al. (2018) con DoubleML y EconML para estimar efectos de tratamiento y efectos heterogéneos CATE descontando variables de confusión.',
                overview: {
                    what: 'Código orientado a medir el efecto real de una intervención o política separándolo de correlaciones inducidas por confusores observados.',
                    how: 'Aplica cross-fitting fuera de muestra con modelos de ML auxiliares para predecir tratamiento y resultado desde las covariables, ortogonaliza los residuos bajo esquemas PLR, PLIV e IRM y valida el sesgo con simulaciones Monte Carlo.',
                    stack: 'Python, DoubleML, EconML (CausalForestDML, LinearDML), Scikit-learn, XGBoost, LightGBM, Matplotlib, Seaborn y pytest.'
                },
                technologies: ['Python', 'DoubleML', 'EconML', 'Causal Inference', 'Scikit-learn', 'XGBoost', 'LightGBM', 'pytest', 'Pandas', 'Matplotlib'],
                domain: 'causal-xai',
                category: 'Inferencia Causal y XAI',
                details: 'Estimación causal con DoubleML (PLR, PLIV, IRM), efectos heterogéneos CATE en EconML y validación Monte Carlo.',
                githubUrl: REPO_BASE + '/tree/main/projects/double-debiased-ml',
                demoUrl: 'projects/double-debiased-ml/demo.html',
                docsUrl: 'projects/double-debiased-ml/Manual.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/08-double-debiased-ml.svg',
                gallery: [
                    { src: 'assets/img/projects/08-double-debiased-ml.svg', caption: 'MCO sesgado frente a residuos ortogonalizados DML' }
                ]
            },
            {
                id: 9,
                caseStudy: {
                    impact: 'AUC 0,89, fidelidad SHAP 0,92 y brecha de paridad demográfica medida (0,16), con informe PDF y simulador What-If en el navegador.'
                },
                title: 'Explicabilidad y sesgos en datos clínicos (XAI)',
                description: 'Auditoría de modelos clínicos sobre una cohorte simulada de UCI inspirada en MIMIC-IV. Entrena TabNet (o Random Forest), verifica fidelidad SHAP/LIME, genera contrafactuales DiCE y mide equidad por subgrupos.',
                overview: {
                    what: 'Proyecto de auditoría sobre modelos médicos de riesgo que revisa precisión predictiva, estabilidad de las explicaciones locales y diferencias entre grupos demográficos.',
                    how: 'Imputa y escala variables clínicas (incluido el hiato aniónico) tras dividir train, validación y test. Ajusta TabNet o Random Forest, mide fidelidad empírica de SHAP y LIME, calcula contrafactuales factibles con DiCE y exporta un informe en PDF y un panel web.',
                    stack: 'Python, PyTorch, TabNet, Scikit-learn, SHAP, LIME, DiCE, ReportLab, React, Plotly y pytest.'
                },
                technologies: ['Python', 'PyTorch', 'TabNet', 'SHAP', 'LIME', 'DiCE', 'XAI', 'ReportLab', 'React', 'Plotly', 'pytest', 'HTML/CSS'],
                domain: 'causal-xai',
                category: 'Inferencia Causal y XAI',
                details: 'Auditoría de riesgo clínico sobre esquema MIMIC-IV con TabNet/RF, SHAP, LIME, DiCE, métricas de equidad, dashboard HTML y PDF.',
                githubUrl: REPO_BASE + '/tree/main/projects/explainable-ai-audit',
                demoUrl: 'projects/explainable-ai-audit/output/dashboard/xai_dashboard.html',
                docsUrl: 'projects/explainable-ai-audit/output/reports/Informe_Ejecutivo_XAI.pdf',
                downloadUrl: '',
                thumbnail: 'projects/explainable-ai-audit/output/figures/05_shap_summary.png',
                gallery: [
                    { src: 'projects/explainable-ai-audit/output/figures/05_shap_summary.png', caption: 'Resumen global de valores SHAP' },
                    { src: 'projects/explainable-ai-audit/output/figures/06_fairness_metrics.png', caption: 'Métricas de equidad por subgrupos' },
                    { src: 'projects/explainable-ai-audit/output/figures/01_roc_curve.png', caption: 'Curva ROC del informe (AUC 0.89)' },
                    { src: 'projects/explainable-ai-audit/output/figures/08_model_comparison.png', caption: 'Comparativa TabNet frente a modelos base' }
                ]
            },
            {
                id: 10,
                title: 'Pipeline MLOps en R (Felicidad Global)',
                description: 'Flujo completo en R orquestado con targets y renv sobre un panel de diez países: valida esquemas en pointblank, compara glmnet, ranger y xgboost en tidymodels, vigila deriva con test KS y expone API en Plumber.',
                overview: {
                    what: 'Proyecto de ingeniería de modelos en R que automatiza todo el ciclo desde la validación tabular hasta el registro en MLflow y servicio en web.',
                    how: 'El grafo DAG en targets genera rezagos e interacciones, aplica reglas de calidad con pointblank, entrena varios regresores en tidymodels, extrae importancia DALEX, detecta cambios de distribución con pruebas Kolmogorov-Smirnov y sirve predicciones vía Plumber y Shiny.',
                    stack: 'R, renv, targets, tidymodels, pointblank, DALEX, MLflow, Plumber, Shiny, Plotly, Quarto y testthat.'
                },
                technologies: ['R', 'targets', 'tidymodels', 'Shiny', 'Plumber', 'MLflow', 'pointblank', 'Quarto', 'testthat', 'Plotly'],
                domain: 'causal-xai',
                category: 'Inferencia Causal y XAI',
                details: 'Pipeline en R con targets, pointblank, tidymodels, DALEX, monitoreo de drift KS, MLflow, Shiny y API REST en Plumber.',
                githubUrl: REPO_BASE + '/tree/main/projects/mlops-happiness-pipeline',
                demoUrl: 'projects/mlops-happiness-pipeline/reports/validation_report.html',
                docsUrl: '',
                downloadUrl: '',
                thumbnail: 'projects/mlops-happiness-pipeline/plots/model_comparison.png',
                gallery: [
                    { src: 'projects/mlops-happiness-pipeline/plots/model_comparison.png', caption: 'Comparativa de modelos en tidymodels' },
                    { src: 'projects/mlops-happiness-pipeline/plots/variable_importance.png', caption: 'Importancia de variables con DALEX' }
                ]
            },
            {
                id: 11,
                title: 'Manifold Learning y Clustering de Densidad',
                description: 'Programa en Python que contrasta proyecciones no lineales (UMAP, t-SNE, PCA) con algoritmos de densidad y grafo (HDBSCAN, DBSCAN, Spectral, GMM) usando asignación húngara y métricas Silhouette y ARI.',
                overview: {
                    what: 'Comparativa de aprendizaje no supervisado para analizar formas no convexas (como lunas, anillos o espirales) donde K-Means falla.',
                    how: 'Proyecta los datos en 2D/3D, ejecuta varios algoritmos de agrupación, alinea etiquetas mediante el algoritmo húngaro para calcular matrices de confusión cuando existe referencia, mide estabilidad por remuestreo y genera vistas interactivas en Plotly.',
                    stack: 'Python, Pandas, Scikit-learn, SciPy, UMAP-learn, HDBSCAN, Plotly, Matplotlib, Seaborn y pytest.'
                },
                technologies: ['Python', 'Scikit-learn', 'UMAP', 'HDBSCAN', 'SciPy', 'Plotly', 'Matplotlib', 'pytest', 'PCA', 'Clustering', 'Pandas'],
                domain: 'deep-learning',
                category: 'Deep Learning',
                details: 'Reducción dimensional UMAP/t-SNE/PCA y clustering HDBSCAN, DBSCAN y Spectral con alineación húngara y gráficos 3D en Plotly.',
                githubUrl: REPO_BASE + '/tree/main/projects/manifold-density-clustering',
                demoUrl: 'projects/manifold-density-clustering/demo.html',
                docsUrl: 'projects/manifold-density-clustering/Manual.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/11-manifold-density-clustering.svg',
                gallery: [
                    { src: 'assets/img/projects/11-manifold-density-clustering.svg', caption: 'DBSCAN frente a K-Means en geometrías no convexas' }
                ]
            },
            {
                id: 12,
                tier: 'academic',
                title: 'Simulador de Ecosistema Artificial',
                description: 'Simulación 2D por agentes sobre una rejilla de 200x200 en Pygame (con opción CLI --headless): modela depredadores, herbívoros, herencia genética de rasgos, estaciones y búsqueda de caminos A*.',
                overview: {
                    what: 'Entorno discreto de vida artificial donde distintas especies buscan alimento, esquivan agua o montañas, transmiten mutaciones genéticas y responden a ciclos climáticos.',
                    how: 'En cada paso actualiza biomasa, estaciones y contagios sobre un mapa cacheado; los agentes navegan usando A* con heurística octil ponderada por coste del terreno y caché espacial, pudiendo ejecutarse en ventana gráfica o por consola para series largas.',
                    stack: 'Python, Pygame, algoritmos propios de agentes, genética, pathfinding A* y pytest.'
                },
                technologies: ['Python', 'Pygame', 'Simulation', 'A* Pathfinding', 'Genetic Algorithms', 'pytest'],
                domain: 'simulation',
                category: 'Simulación y Modelado Artificial',
                details: 'Simulación 2D en rejilla 200x200 con Pygame y CLI --headless, búsqueda A* por terreno y evolución genética.',
                githubUrl: REPO_BASE + '/tree/main/projects/artificial-ecosystem-simulator',
                demoUrl: 'projects/artificial-ecosystem-simulator/demo.html',
                docsUrl: 'projects/artificial-ecosystem-simulator/Manual.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/12-artificial-ecosystem-simulator.svg',
                gallery: [
                    { src: 'assets/img/projects/12-artificial-ecosystem-simulator.svg', caption: 'Ciclos de población y rutas A* sobre el mapa' }
                ]
            },
            {
                id: 13,
                tier: 'academic',
                title: 'Modelo Evolutivo de Civilización',
                description: 'Simulación estocástica sobre mapas procedimentales que sigue la expansión y caída de culturas rivales según clima, relieve y recursos, modelando demografía, comercio, alianzas y avance tecnológico en Python.',
                overview: {
                    what: 'Modelo espacial de macrohistoria en NumPy donde varias civilizaciones compiten por territorio mientras cambian el clima, la población y las relaciones diplomáticas.',
                    how: 'Genera mapas de biomas y relieve vectorizados en NumPy, simula eras geológicas y climáticas, propaga población y conflictos entre celdas adyacentes, actualiza redes de alianzas con NetworkX y guarda 11 gráficos resumen en disco.',
                    stack: 'Python, NumPy, SciPy, Pandas, NetworkX, Matplotlib y pytest.'
                },
                technologies: ['Python', 'NumPy', 'SciPy', 'Pandas', 'NetworkX', 'Matplotlib', 'Simulation', 'pytest'],
                domain: 'simulation',
                category: 'Simulación y Modelado Artificial',
                details: 'Simulación en cuadrícula con clima, eventos geológicos, migraciones, redes diplomáticas y 11 gráficos de evolución.',
                githubUrl: REPO_BASE + '/tree/main/projects/civilization-evolution-model',
                demoUrl: 'projects/civilization-evolution-model/demo.html',
                docsUrl: 'projects/civilization-evolution-model/Manual.pdf',
                downloadUrl: '',
                thumbnail: 'projects/civilization-evolution-model/Resultados/final_spatial_dashboard.png',
                gallery: [
                    { src: 'projects/civilization-evolution-model/Resultados/final_spatial_dashboard.png', caption: 'Mapa espacial de biomas y asentamientos' },
                    { src: 'projects/civilization-evolution-model/Resultados/final_dashboard.png', caption: 'Resumen evolutivo de variables macro' },
                    { src: 'projects/civilization-evolution-model/Resultados/diplomatic_network.png', caption: 'Red de alianzas y conflictos' },
                    { src: 'projects/civilization-evolution-model/Resultados/territorial_control.png', caption: 'Distribución de control territorial' }
                ]
            },
            {
                id: 14,
                title: 'Análisis de Ventas de BMW (2010–2024)',
                description: 'Estudio en Python sobre 50.000 registros de ventas BMW (2010–2024) que recorre limpieza de atípicos, depreciación, elasticidad, PCA, clustering K-Means y pipelines en Scikit-learn con informe HTML.',
                overview: {
                    what: 'Análisis exploratorio y de regresión sobre 50.000 operaciones simuladas de venta BMW, donde los predictores se generaron de forma casi independiente y un R² cercano a 0 confirma que el pipeline no memoriza ruido.',
                    how: 'Detecta atípicos por IQR, desglosa volumen por año, región y motorización, calcula curvas de depreciación y elasticidad, agrupa segmentos mediante PCA + K-Means, ajusta regresores con OneHotEncoder y genera 14 gráficos junto a un informe HTML.',
                    stack: 'Python, Pandas, NumPy, SciPy, Scikit-learn, Matplotlib, Seaborn, Plotly, HTML/CSS y pytest.'
                },
                technologies: ['Python', 'Pandas', 'Scikit-learn', 'SciPy', 'Matplotlib', 'Seaborn', 'Plotly', 'pytest', 'PCA', 'Clustering', 'HTML/CSS'],
                domain: 'statistics',
                category: 'Análisis Estadístico y Multivariante',
                details: 'Estudio estadístico sobre 50.000 ventas BMW (2010-2024) con PCA, K-Means, depreciación, 14 gráficos e informe HTML.',
                githubUrl: REPO_BASE + '/tree/main/projects/bmw-sales-analysis',
                demoUrl: 'projects/bmw-sales-analysis/reports/BMW_Sales_Report.html',
                docsUrl: '',
                downloadUrl: '',
                thumbnail: 'projects/bmw-sales-analysis/figures/10_market_segmentation.png',
                gallery: [
                    { src: 'projects/bmw-sales-analysis/figures/10_market_segmentation.png', caption: 'Segmentación de mercado con K-Means' },
                    { src: 'projects/bmw-sales-analysis/figures/12_ml_price_prediction.png', caption: 'Evaluación predictiva de precios' },
                    { src: 'projects/bmw-sales-analysis/figures/11_depreciation_analysis.png', caption: 'Depreciación media por modelo' },
                    { src: 'projects/bmw-sales-analysis/figures/14_pca_analysis.png', caption: 'Proyección PCA de variables comerciales' }
                ]
            },
            {
                id: 15,
                tier: 'academic',
                title: 'ACP – Proyecto Teno',
                description: 'Informe en SPSS que resume 10 variables fisicoquímicas del suelo en 39 parcelas de la península de Teno mediante Análisis de Componentes Principales, contraste KMO/Bartlett y rotaciones Varimax, Quartimax y Equamax.',
                overview: {
                    what: 'Trabajo estadístico universitario sobre mediciones de suelo (pH, materia orgánica, cationes, fósforo y saturación) en parcelas ganaderas de Teno.',
                    how: 'Estandariza con puntuaciones Z, comprueba normalidad Kolmogorov-Smirnov y adecuación muestral KMO/Bartlett, retiene cuatro componentes según Kaiser (78,2% de varianza explicada) y compara interpretabilidad con rotaciones ortogonales.',
                    stack: 'IBM SPSS Statistics.'
                },
                technologies: ['SPSS', 'PCA', 'Multivariate Statistics'],
                domain: 'statistics',
                category: 'Análisis Estadístico y Multivariante',
                details: 'Informe ACP en SPSS sobre 39 parcelas de suelo en Teno con KMO, Bartlett, criterio de Kaiser (78,2% varianza) y rotaciones.',
                githubUrl: REPO_BASE + '/blob/main/projects/multivariate-reports/ACP_Teno.pdf',
                demoUrl: '',
                docsUrl: 'projects/multivariate-reports/ACP_Teno.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/15-acp-teno.svg',
                gallery: [
                    { src: 'assets/img/projects/15-acp-teno.svg', caption: 'Gráfico de sedimentación y varianza acumulada (78,2% en 4 CP)' }
                ]
            },
            {
                id: 16,
                tier: 'academic',
                title: 'Clustering – Proyecto Teno (Dataset Iris)',
                description: 'Informe en SPSS de análisis clúster y ANOVA: bajo la portada de Proyecto Teno contrasta la clasificación botánica de los 150 ejemplares Iris mediante enlace simple, método de Ward, K-Medias y ANOVA.',
                overview: {
                    what: 'Estudio estadístico sobre agrupación no supervisada para contrastar si las clases naturales de tres especies Iris coinciden con particiones numéricas (presentado bajo la plantilla Proyecto Teno).',
                    how: 'Tipifica las cuatro medidas de pétalos y sépalos, calcula distancias Euclídea y de Mahalanobis, traza dendrogramas jerárquicos, converge K-Medias en k=3 y mide qué variable separa mejor con ANOVA (PETALLEN F=1233,69).',
                    stack: 'IBM SPSS Statistics.'
                },
                technologies: ['SPSS', 'Clustering', 'ANOVA', 'Multivariate Statistics'],
                domain: 'statistics',
                category: 'Análisis Estadístico y Multivariante',
                details: 'Análisis clúster en SPSS (portada Proyecto Teno sobre los 150 casos de Iris) con Ward, K-Medias y contraste ANOVA.',
                githubUrl: REPO_BASE + '/blob/main/projects/multivariate-reports/Cluster_Teno.pdf',
                demoUrl: '',
                docsUrl: 'projects/multivariate-reports/Cluster_Teno.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/16-cluster-teno-iris.svg',
                gallery: [
                    { src: 'assets/img/projects/16-cluster-teno-iris.svg', caption: 'Partición K-Medias (k=3) sobre medidas de pétalo y sépalo' }
                ]
            },
            {
                id: 17,
                tier: 'academic',
                title: 'Regresión Lineal – Ríos de Nueva York',
                description: 'Informe en SPSS de regresión lineal múltiple sobre calidad del agua en 20 ríos de Nueva York (datos de Ali S. Hadi): modela el nitrógeno según usos del suelo aplicando Forward Selection, Durbin-Watson y distancia de Cook.',
                overview: {
                    what: 'Análisis ambiental para identificar qué porcentaje de suelo agrícola, forestal, industrial o residencial explica mejor la concentración de nitrógeno en veinte cuencas.',
                    how: 'Detecta colinealidad severa en el modelo completo (VIF hasta 16,73), selecciona FORESTAL y COMIND por Forward Selection (R² ajustado 0,657) y verifica normalidad de residuos, Durbin-Watson (1,507) y observaciones influyentes.',
                    stack: 'IBM SPSS Statistics.'
                },
                technologies: ['SPSS', 'Regression', 'Multivariate Statistics'],
                domain: 'statistics',
                category: 'Análisis Estadístico y Multivariante',
                details: 'Regresión múltiple en SPSS sobre 20 ríos de Nueva York con Forward Selection, diagnóstico VIF, Durbin-Watson y Cook.',
                githubUrl: REPO_BASE + '/blob/main/projects/multivariate-reports/Regresion_Lineal_Rios_Nueva_York.pdf',
                demoUrl: '',
                docsUrl: 'projects/multivariate-reports/Regresion_Lineal_Rios_Nueva_York.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/17-regresion-rios-ny.svg',
                gallery: [
                    { src: 'assets/img/projects/17-regresion-rios-ny.svg', caption: 'Ajuste OLS por Forward Selection (nitrógeno vs. suelo industrial)' }
                ]
            },
            {
                id: 18,
                tier: 'academic',
                title: 'Clustering – Ríos de Nueva York',
                description: 'Presentación en SPSS y R sobre 20 ríos de Nueva York que compara cinco enlaces jerárquicos, selección del número de grupos en factoextra (k=2), K-Medias, PCA y validación con ANOVA.',
                overview: {
                    what: 'Segmentación multivariante de 20 cuencas fluviales por su nivel de nitrógeno y uso del suelo circundante para localizar perfiles urbanos extremos.',
                    how: 'Estandariza cinco variables, evalúa Codo y Silueta en R hasta fijar k=2, proyecta sobre componentes principales mostrando el aislamiento del río 5 frente al resto y valida la discriminación con ANOVA (RESIDENCIAL F=479,50).',
                    stack: 'IBM SPSS Statistics y R (factoextra, gráficos 3D).'
                },
                technologies: ['SPSS', 'R', 'Clustering', 'PCA', 'Multivariate Statistics'],
                domain: 'statistics',
                category: 'Análisis Estadístico y Multivariante',
                details: 'Clustering en SPSS y R sobre 20 ríos de Nueva York: 5 enlaces, Codo/Silueta en k=2, PCA aislando el río 5 y ANOVA.',
                githubUrl: REPO_BASE + '/blob/main/projects/multivariate-reports/Cluster_Rios_Nueva_York.pdf',
                demoUrl: '',
                docsUrl: 'projects/multivariate-reports/Cluster_Rios_Nueva_York.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/18-cluster-rios-ny.svg',
                gallery: [
                    { src: 'assets/img/projects/18-cluster-rios-ny.svg', caption: 'Proyección PCA aislando el río 5 frente al grupo rural' }
                ]
            },
            {
                id: 19,
                title: 'Dashboard Fútbol Internacional',
                description: 'Libro de Power BI (.pbix) con 19 páginas y 45 visuales sobre partidos históricos entre selecciones nacionales. Resume rachas anuales, títulos en Mundiales/Eurocopas y medias de goles mediante medidas en DAX.',
                overview: {
                    what: 'Informe en Power BI Desktop pensado para filtrar históricamente el rendimiento de selecciones nacionales en torneos oficiales y amistosos.',
                    how: 'Relaciona el histórico de partidos internacionales con medidas personalizadas en DAX para victorias con y sin amistosos, promedio de goles a favor o en contra y balance como local o visitante a lo largo de 19 pestañas.',
                    stack: 'Power BI Desktop, DAX y Power Query.'
                },
                technologies: ['Power BI', 'DAX', 'Power Query', 'BI'],
                domain: 'bi',
                category: 'Business Intelligence',
                details: 'Archivo Power BI (.pbix) de 19 páginas y 45 visuales con medidas DAX sobre partidos de selecciones nacionales.',
                githubUrl: REPO_BASE + '/blob/main/projects/powerbi-dashboards/FutbolInternacional.pbix',
                demoUrl: '',
                docsUrl: '',
                downloadUrl: 'projects/powerbi-dashboards/FutbolInternacional.pbix',
                thumbnail: 'assets/img/projects/19-powerbi-futbol.svg',
                gallery: [
                    { src: 'assets/img/projects/19-powerbi-futbol.svg', caption: 'Indicadores DAX de selecciones internacionales y promedio de goles' }
                ]
            },
            {
                id: 20,
                title: 'Dashboard Análisis de Libros',
                description: 'Informe en Power BI (.pbix) de 6 páginas y 15 visuales sobre catálogos editoriales. Examina la relación entre número de páginas, año de publicación, género y valoración media de lectura.',
                overview: {
                    what: 'Cuadro de mando en Power BI centrado en explorar catálogos de libros por tamaño, temática y puntuaciones.',
                    how: 'Organiza el modelo tabular con filtros cruzados por extensión y categoría y construye seis hojas con dispersión, promedios por año y resúmenes mediante agregaciones nativas de Power BI.',
                    stack: 'Power BI Desktop, DAX y Power Query.'
                },
                technologies: ['Power BI', 'DAX', 'Power Query', 'Data Visualization'],
                domain: 'bi',
                category: 'Business Intelligence',
                details: 'Archivo Power BI (.pbix) de 6 páginas y 15 visuales con filtros cruzados sobre catálogos editoriales.',
                githubUrl: REPO_BASE + '/blob/main/projects/powerbi-dashboards/Libros.pbix',
                demoUrl: '',
                docsUrl: '',
                downloadUrl: 'projects/powerbi-dashboards/Libros.pbix',
                thumbnail: 'assets/img/projects/20-powerbi-libros.svg',
                gallery: [
                    { src: 'assets/img/projects/20-powerbi-libros.svg', caption: 'Relación entre páginas y puntuación media por categoría editorial' }
                ]
            },
            {
                id: 21,
                tier: 'academic',
                title: 'Modelado LOESS, Clustering y PCA',
                description: 'Script completo de estadística aplicada en R con regresión OLS y LOESS, contrastes de normalidad, estabilidad PCA con 1.000 réplicas Bootstrap, cinco dendrogramas, K-Medoides/K-Means y salidas en Plotly 3D.',
                overview: {
                    what: 'Guion de análisis estadístico en R aplicable tanto sobre datos propios como con el juego de pruebas integrado para evaluar regresión, dimensionalidad y segmentos en un solo flujo.',
                    how: 'Ajusta regresión OLS (ANOVA, VIF, Shapiro-Wilk, Breusch-Pagan, Cook), traza suavizado local tricúbico LOESS, valida KMO y Bartlett antes de lanzar Bootstrap sobre cargas PCA y elige el mejor k entre cinco enlaces jerárquicos, PAM y K-Means.',
                    stack: 'R (car, lmtest, psych, FactoMineR, boot, cluster, factoextra, ggplot2 y Plotly).'
                },
                technologies: ['R', 'FactoMineR', 'factoextra', 'ggplot2', 'Plotly', 'Statistics', 'LOESS', 'PCA', 'Clustering'],
                domain: 'statistics',
                category: 'Análisis Estadístico y Multivariante',
                details: 'Script en R con diagnósticos OLS, curvas LOESS, Bootstrap PCA, 5 dendrogramas, PAM/K-Means y gráficos 3D.',
                githubUrl: REPO_BASE + '/blob/main/projects/r-statistical-modeling/modelado_loess_clustering_pca.R',
                demoUrl: 'projects/r-statistical-modeling/demo.html',
                docsUrl: '',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/21-r-loess-clustering-pca.svg',
                gallery: [
                    { src: 'assets/img/projects/21-r-loess-clustering-pca.svg', caption: 'Suavizado LOESS tricúbico y contraste frente a ajuste lineal' }
                ]
            },
            {
                id: 22,
                tier: 'academic',
                title: 'Regresión LOESS, Bootstrap y PCA',
                description: 'Script en R centrado en contrastes e inferencia cuando existen relaciones curvas o colinealidad: compara selección stepAIC frente a suavizado LOESS, calcula intervalos Bootstrap y aplica rotaciones GPArotation.',
                overview: {
                    what: 'Script en R orientado a comprobar estabilidad de coeficientes e interpretar estructuras latentes cuando el ajuste lineal básico no basta.',
                    how: 'Depura observaciones (o carga una muestra sintética), ejecuta selección bidireccional con stepAIC y control VIF, obtiene intervalos al 95% mediante 1.000 réplicas Bootstrap, dibuja LOESS en ggplot2 y rota factores con Varimax, Quartimax y Equamax.',
                    stack: 'R (MASS, boot, GPArotation, psych, FactoMineR, factoextra, ggplot2 y Plotly).'
                },
                technologies: ['R', 'FactoMineR', 'ggplot2', 'Plotly', 'Statistics', 'LOESS', 'Bootstrap', 'PCA'],
                domain: 'statistics',
                category: 'Análisis Estadístico y Multivariante',
                details: 'Script en R con stepAIC, VIF, intervalos Bootstrap al 95%, curvas LOESS y rotaciones Varimax/Quartimax/Equamax.',
                githubUrl: REPO_BASE + '/blob/main/projects/r-statistical-modeling/regresion_loess_bootstrap_pca.R',
                demoUrl: 'projects/r-statistical-modeling/demo.html',
                docsUrl: '',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/22-r-loess-bootstrap-pca.svg',
                gallery: [
                    { src: 'assets/img/projects/22-r-loess-bootstrap-pca.svg', caption: 'Distribución Bootstrap de la pendiente e intervalo al 95%' }
                ]
            },
            {
                id: 23,
                title: 'Optimización de Localización (MILP)',
                description: 'Modelo de investigación operativa en Python que resuelve dónde abrir almacenes y cómo repartir clientes al menor coste total combinando formulaciones Uncapacitated, Capacitated y p-Median con OR-Tools CBC y NetworkX.',
                overview: {
                    what: 'Solucionador de localización de instalaciones que equilibra el coste fijo de apertura de cada almacén frente al coste de transporte hacia los puntos de demanda.',
                    how: 'Plantea variables binarias de apertura y flujos continuos de asignación bajo tres variantes clásicas (sin límite de capacidad, con tope de capacidad y p-Mediana), resuelve hasta optimalidad exacta con el solver MILP CBC y dibuja la red resultante.',
                    stack: 'Python, Google OR-Tools (pywraplp / CBC), NumPy, NetworkX, Matplotlib y pytest.'
                },
                technologies: ['Python', 'OR-Tools', 'MILP', 'NetworkX', 'NumPy', 'Matplotlib', 'pytest'],
                domain: 'optimization',
                category: 'Optimización',
                details: 'Formulación MILP en Python con OR-Tools CBC (Uncapacitated, Capacitated y p-Median) y grafo bipartito en NetworkX.',
                githubUrl: REPO_BASE + '/blob/main/projects/python-route-optimization/facility_location_optimization.py',
                demoUrl: 'projects/python-route-optimization/demo.html',
                docsUrl: '',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/23-facility-location-milp.svg',
                gallery: [
                    { src: 'assets/img/projects/23-facility-location-milp.svg', caption: 'Red bipartita óptima de almacenes abiertos y clientes asignados' }
                ]
            },
            {
                id: 24,
                title: 'Optimización de Rutas CDARP-TW',
                description: 'Planificador de rutas para el problema Dial-a-Ride con capacidad y ventanas horarias (CDARP-TW). Modela recogidas y entregas emparejadas en OR-Tools con programación por restricciones y traza los recorridos.',
                overview: {
                    what: 'Programa en Python que organiza rutas de vehículos bajo demanda asegurando que cada recogida se realice antes que su entrega en el mismo vehículo y dentro de horario.',
                    how: 'Genera matrices factibles de tiempos y distancias desde depósito, impone restricciones fuertes en pywrapcp para precedencia, carga acumulada y ventanas temporales, y grafica los circuitos de la flota.',
                    stack: 'Python, Google OR-Tools (pywrapcp RoutingModel), NumPy, Matplotlib y pytest.'
                },
                technologies: ['Python', 'OR-Tools', 'Constraint Programming', 'NumPy', 'Matplotlib', 'Optimization', 'pytest'],
                domain: 'optimization',
                category: 'Optimización',
                details: 'Solver de routing CDARP-TW en OR-Tools pywrapcp con precedencia, ventanas horarias, límite de capacidad y mapa de rutas.',
                githubUrl: REPO_BASE + '/blob/main/projects/python-route-optimization/cdarp_tw_route_optimization.py',
                demoUrl: 'projects/python-route-optimization/demo.html',
                docsUrl: '',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/24-cdarp-tw-routing.svg',
                gallery: [
                    { src: 'assets/img/projects/24-cdarp-tw-routing.svg', caption: 'Circuitos vehículo-cliente cumpliendo capacidad y ventanas horarias' }
                ]
            },
            {
                id: 25,
                featured: true,
                featuredRank: 1,
                caseStudy: {
                    impact: '€1,356,003 analizados en 2.874 pedidos limpios (tras filtrar 45 duplicados y 12 líneas negativas), con 7 controles de calidad SQL/pytest a 0 fallos.'
                },
                title: 'Análisis SQL de E-Commerce',
                description: 'Flujo relacional en SQLite y Python que depura pedidos duplicados o negativos, calcula KPIs mensuales con Window Functions, retención de cohortes, segmentación RFM y 7 controles automáticos en pytest.',
                overview: {
                    what: 'Caso práctico de análisis SQL sobre tablas simuladas de clientes, productos, pedidos y líneas de pedido para obtener métricas fiables de facturación y retención.',
                    how: 'Carga los CSV en SQLite y ejecuta cinco bloques SQL: deduplicación por ROW_NUMBER() y normalización de regiones nulas; facturación mensual con LAG() y media móvil 3M; matriz de cohortes M0–M6; deciles/cuartiles RFM con NTILE(4); y 7 tests automáticos previos al informe HTML/SVG.',
                    stack: 'SQL (SQLite, CTEs y funciones ventana), Python, Pandas, NumPy, pytest y HTML/SVG.'
                },
                technologies: ['SQL', 'SQLite', 'Python', 'Pandas', 'Window Functions', 'Cohort Analysis', 'RFM', 'pytest', 'HTML/CSS'],
                domain: 'bi',
                category: 'Business Intelligence & SQL',
                details: 'Pipeline SQLite con ROW_NUMBER(), LAG/SUM OVER, cohortes M0-M6, RFM con NTILE(4), 7 tests de calidad y reporte HTML/SVG.',
                githubUrl: REPO_BASE + '/tree/main/projects/sql-ecommerce-analytics',
                demoUrl: 'projects/sql-ecommerce-analytics/reports/sql_analytics_report.html',
                docsUrl: '',
                downloadUrl: '',
                thumbnail: 'projects/sql-ecommerce-analytics/figures/monthly_revenue_trend.svg',
                gallery: [
                    { src: 'projects/sql-ecommerce-analytics/figures/monthly_revenue_trend.svg', caption: 'Ingresos mensuales y media móvil de 3 meses' },
                    { src: 'projects/sql-ecommerce-analytics/figures/rfm_segmentation.svg', caption: 'Facturación por segmento de cliente RFM' },
                    { src: 'projects/sql-ecommerce-analytics/figures/cohort_retention.svg', caption: 'Retención media de cohortes (M0–M6)' }
                ]
            },
            {
                id: 26,
                featured: true,
                featuredRank: 5,
                caseStudy: {
                    impact: '96,2% de precisión, 100% de recall y F1 de 0,980 en test sobre 1.500 trayectos (€11.156 de exceso estimado) junto a comparador web Ruta A vs. B.'
                },
                title: 'Analítica Logística y Optimización de Rutas',
                description: 'Análisis sobre 1.500 trayectos de transporte que estima consumo normal con Gradient Boosting, detecta anomalías de gasóleo con Isolation Forest y compara peajes frente a rutas nacionales en la web.',
                overview: {
                    what: 'Proyecto de analítica de flotas que combina un detector de sobreconsumo de combustible en Python con una calculadora web para comparar rentabilidad entre dos alternativas de ruta.',
                    how: 'Sobre un split estratificado 70/30 sin filtraciones, un modelo Huber GBR predice el consumo esperado según distancia, peso, pendiente y clima (R² 0,990, MAE 7,1 L). Isolation Forest evalúa los residuos en test para marcar alertas (F1 0,980), mientras la calculadora web desglosa margen neto, coste/km y CO₂ entre Ruta A y Ruta B.',
                    stack: 'Python, Pandas, NumPy, Scikit-learn (GradientBoostingRegressor, IsolationForest), HTML/JavaScript y pytest.'
                },
                technologies: ['Python', 'Scikit-learn', 'Pandas', 'Machine Learning', 'JavaScript', 'HTML/CSS', 'pytest'],
                domain: 'predictive',
                category: 'Modelos Predictivos y ML',
                details: 'Modelo Huber GBR + Isolation Forest sobre 1.500 trayectos (F1 0,980 en test) unido a una calculadora web de costes por ruta.',
                githubUrl: REPO_BASE + '/tree/main/projects/logistics-fleet-analytics',
                demoUrl: 'projects/logistics-fleet-analytics/calculator/index.html',
                docsUrl: '',
                downloadUrl: '',
                thumbnail: 'projects/logistics-fleet-analytics/figures/fuel_anomalies.svg',
                gallery: [
                    { src: 'projects/logistics-fleet-analytics/figures/fuel_anomalies.svg', caption: 'Alertas de consumo anómalo (GBR + Isolation Forest)' },
                    { src: 'projects/logistics-fleet-analytics/figures/route_profitability.svg', caption: 'Margen neto (%) y coste por kilómetro en corredores' }
                ]
            },
            {
                id: 27,
                featured: true,
                featuredRank: 2,
                caseStudy: {
                    impact: '€965,568 en ingresos netos (margen bruto 71.8%) sobre 8,691 pedidos limpios, 347 duplicados eliminados y 8/8 tests de calidad PASS.'
                },
                title: 'Analytics Engineering con dbt y DuckDB/SQL',
                description: 'Proyecto dbt con macros Jinja source()/ref() por capas (staging, intermediate y 3 marts: MRR/churn, LTV:CAC y planes) sobre datos multimoneda EUR/USD/GBP y 8 tests automáticos de calidad.',
                overview: {
                    what: 'Arquitectura moderna de Analytics Engineering que transforma exportaciones crudas de retail y suscripciones en tablas analíticas listas para dirección.',
                    how: 'Declara fuentes en sources.yml y enlaza modelos con ref() (más opción --live-fx a Frankfurter API). Construye vistas staging con deduplicación, enriquecimiento multimoneda en intermediate y 3 marts (mensual, canal y planes Starter/Growth/Scale; mejor canal: Referral 20.4x vs. Paid Search 2.2x) con descarga CSV y modo claro/oscuro.',
                    stack: 'dbt (Jinja source/ref), DuckDB / SQLite, SQL (CTEs y Window Functions), Python, Pandas, NumPy, YAML y pytest.'
                },
                technologies: ['dbt', 'DuckDB', 'SQL', 'SQLite', 'Python', 'Pandas', 'YAML', 'pytest', 'HTML/CSS'],
                domain: 'bi',
                category: 'Business Intelligence & SQL',
                details: 'Capas staging/intermediate/3 marts en dbt Jinja, conversión EUR/USD/GBP, unit economics LTV:CAC, 8 tests DQ y explorador SQL interactivo.',
                githubUrl: REPO_BASE + '/tree/main/projects/retail-dbt-analytics',
                demoUrl: 'projects/retail-dbt-analytics/demo.html',
                docsUrl: '',
                downloadUrl: '',
                thumbnail: 'projects/retail-dbt-analytics/figures/mrr_margin_trend.svg',
                gallery: [
                    { src: 'projects/retail-dbt-analytics/figures/mrr_margin_trend.svg', caption: 'Ingresos netos mensuales (EUR), media móvil 3M y margen bruto' },
                    { src: 'projects/retail-dbt-analytics/figures/channel_ltv_cac.svg', caption: 'Unit economics por canal: LTV bruto frente a CAC' },
                    { src: 'projects/retail-dbt-analytics/figures/dq_lineage_summary.svg', caption: 'Linaje raw → staging → intermediate → marts y auditoría 8/8 DQ' }
                ]
            },
            {
                id: 28,
                featured: true,
                featuredRank: 3,
                caseStudy: {
                    impact: 'Veredicto SHIP (N = 28,000): lift +1.08 pp (p = 0.00023), CUPED -27.5% varianza RPV, Novelty STABLE e impacto de €1,173,081/año.'
                },
                title: 'A/B Testing y Experimentación de Producto',
                description: 'Evaluación de un rediseño de checkout (14 días, N = 28.000): potencia, SRM, z-test, bootstrap (4.000), Bayes, CUPED (-27.5% varianza), Novelty Check y Holm-Bonferroni.',
                overview: {
                    what: 'Marco completo de experimentación de producto para decidir con rigor si desplegar, iterar o detener un nuevo flujo de compra en 1 página.',
                    how: 'Comprueba SRM por chi-cuadrado, estima lift de conversión (z-test, bootstrap y Bayes P(B > A)), aplica CUPED con gasto previo 90d sobre RPV (-27.5% varianza), evalúa estabilidad Semana 1 vs 2, vigila guardrails con umbrales prácticos y corrige segmentos con Holm-Bonferroni. Incluye calculadora con 3 escenarios.',
                    stack: 'Python, SciPy, Pandas, NumPy, HTML/JavaScript, SVG y pytest.'
                },
                technologies: ['Python', 'A/B Testing', 'SciPy', 'Pandas', 'NumPy', 'CUPED', 'JavaScript', 'pytest', 'HTML/CSS'],
                domain: 'statistics',
                category: 'Estadística y Experimentación',
                details: 'Análisis A/B end-to-end con SRM, potencia, bootstrap, Bayes, CUPED, trayectoria 14 días (novelty check), Holm-Bonferroni y calculadora interactiva.',
                githubUrl: REPO_BASE + '/tree/main/projects/ab-testing-experimentation',
                demoUrl: 'projects/ab-testing-experimentation/demo.html',
                docsUrl: '',
                downloadUrl: '',
                thumbnail: 'projects/ab-testing-experimentation/figures/ab_lift_ci.svg',
                gallery: [
                    { src: 'projects/ab-testing-experimentation/figures/ab_lift_ci.svg', caption: 'Forest plot del lift de conversión e IC 95% por segmento' },
                    { src: 'projects/ab-testing-experimentation/figures/daily_trajectory.svg', caption: 'Trayectoria acumulada días 1–14 y novelty check (S1 vs S2)' },
                    { src: 'projects/ab-testing-experimentation/figures/bootstrap_posterior.svg', caption: 'Distribución bootstrap y probabilidad Bayesiana P(B > A)' },
                    { src: 'projects/ab-testing-experimentation/figures/power_mde_curve.svg', caption: 'Curva de tamaño muestral frente a MDE relativo' }
                ]
            },
            {
                id: 29,
                featured: true,
                featuredRank: 4,
                caseStudy: {
                    impact: '€678,096 en 3,415 pedidos (margen 25.9%, brecha regional de 11.7 pp), Excel con formato condicional, 18 medidas DAX y PDF ejecutivo.'
                },
                title: 'Pack Ejecutivo Excel + Power BI (Retail Iberia)',
                description: 'Entregable P&L con libro Excel (.xlsx) de fórmulas vivas, formato condicional y gráficos nativos, kit Power BI (18 medidas DAX, Power Query M, esquema en estrella y RLS) y PDF ejecutivo.',
                overview: {
                    what: 'Cuadro de mando financiero y comercial para diagnosticar desviaciones vs. presupuesto, erosión de margen por mix/descuento (brecha regional de 11.7 pp) y Pareto ABC.',
                    how: 'Genera esquema en estrella en UTF-8 (Cataluña, Andalucía, Electrónica), libro .xlsx descargable con 6 pestañas automatizadas, reglas de formato condicional y barras de datos, PDF ejecutivo de 1 página, DAX/Power Query M listos para Power BI y visor web con filtros cruzados por año y categoría.',
                    stack: 'Excel (.xlsx), openpyxl, Power BI, DAX, Power Query (M), Python, Pandas, PDF y pytest.'
                },
                technologies: ['Excel', 'Power BI', 'DAX', 'Power Query', 'Python', 'openpyxl', 'Pandas', 'pytest', 'HTML/CSS'],
                domain: 'bi',
                category: 'Business Intelligence & SQL',
                details: 'Pack Retail Iberia con .xlsx descargable (SUMIFS/IFERROR, formato condicional y 2 gráficos), 18 medidas DAX, Power Query M y PDF.',
                githubUrl: REPO_BASE + '/tree/main/projects/retail-bi-excel-pack',
                demoUrl: 'projects/retail-bi-excel-pack/demo.html',
                docsUrl: 'projects/retail-bi-excel-pack/reports/Resumen_Ejecutivo_Retail_BI.pdf',
                downloadUrl: 'projects/retail-bi-excel-pack/output/Retail_Executive_KPI_Pack.xlsx',
                thumbnail: 'projects/retail-bi-excel-pack/figures/revenue_vs_budget.svg',
                gallery: [
                    { src: 'projects/retail-bi-excel-pack/figures/revenue_vs_budget.svg', caption: 'Ingresos reales mensuales frente a presupuesto (EUR)' },
                    { src: 'projects/retail-bi-excel-pack/figures/region_margin_mix.svg', caption: 'Desviación vs. presupuesto y margen bruto por región' },
                    { src: 'projects/retail-bi-excel-pack/figures/pareto_abc_profit.svg', caption: 'Análisis Pareto ABC de beneficio bruto acumulado por SKU' }
                ]
            }
        ],
        en: [
            {
                id: 0,
                featured: true,
                featuredRank: 6,
                caseStudy: {
                    impact: 'Loads CSV/Excel files in browser memory, cleans missing values, runs statistical tests, and exports Python scripts or PDF reports with no server uploads.'
                },
                title: 'EDA Master PRO',
                description: 'Browser-based web tool to inspect CSV or Excel files locally, handle missing values, run statistical tests, and try quick baseline models without uploading files to an external server.',
                overview: {
                    what: 'Client-side exploratory analysis app designed for fast tabular inspection without opening Python or sending sensitive files over the network.',
                    how: 'After loading a CSV/Excel file (or the one-click sample dataset), background Web Workers compute summaries, impute nulls, flag outliers, run ANOVA or Chi-squared tests, fit basic models, and export matching Python code or PDF summaries.',
                    stack: 'JavaScript (ES6+), PapaParse, Web Workers, Arquero, Vega-Lite, Plotly, jsPDF, and HTML/CSS.'
                },
                technologies: ['JavaScript (ES6+)', 'Vega-Lite', 'Plotly', 'Arquero', 'PapaParse', 'Web Workers', 'jsPDF', 'HTML/CSS'],
                domain: 'predictive',
                category: 'Data Analysis & AutoML',
                details: 'Client-side browser app for CSV/Excel cleaning, statistical testing, and quick baseline modeling with Python and PDF export.',
                githubUrl: REPO_BASE + '/tree/main/projects/eda-master-pro',
                demoUrl: 'projects/eda-master-pro/index.html',
                docsUrl: 'projects/eda-master-pro/Manual.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/00-eda-master-pro.svg',
                gallery: [
                    { src: 'assets/img/projects/00-eda-master-pro.svg', caption: 'Feature distribution and Gaussian KDE overlay' }
                ]
            },
            {
                id: 1,
                title: 'House Price Prediction',
                description: 'Python benchmark comparing eight regression models on California census housing data. Includes cross-validated scaling pipelines, grid search, and residual checks around the $500,001 price cap.',
                overview: {
                    what: 'Applied regression study testing how linear baselines compare against tree ensembles and support vector machines on California district housing values.',
                    how: 'Splits train and test sets prior to scaling features (with an offline --synthetic option). Compares eight algorithms via shuffled K-Fold CV, inspects residual patterns, and checks upper-tail censoring at $500,001.',
                    stack: 'Python, Pandas, NumPy, Scikit-learn, XGBoost, LightGBM, Matplotlib, Seaborn, and pytest.'
                },
                technologies: ['Python', 'Scikit-learn', 'XGBoost', 'LightGBM', 'Pandas', 'Matplotlib', 'Seaborn', 'pytest'],
                domain: 'predictive',
                category: 'Predictive Modeling & ML',
                details: 'Benchmark of eight regressors on California Housing (plus offline --synthetic mode) with Scikit-learn, XGBoost, and LightGBM.',
                githubUrl: REPO_BASE + '/tree/main/projects/house-price-prediction',
                demoUrl: 'projects/house-price-prediction/demo.html',
                docsUrl: 'projects/house-price-prediction/Manual.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/01-house-price-prediction.svg',
                gallery: [
                    { src: 'assets/img/projects/01-house-price-prediction.svg', caption: 'Actual vs. predicted housing price (Gradient Boosting) and $500k cap' }
                ]
            },
            {
                id: 2,
                title: 'Company Sales Forecasting',
                description: 'Daily demand forecasting project pairing Prophet seasonal decomposition with step-by-step recursive XGBoost predictions using lagged features, backed by ACF/PACF diagnostics.',
                overview: {
                    what: 'Time-series forecasting project over a 2022–2024 daily sales series built to capture weekly cycles, holidays, trend shifts, and marketing spend.',
                    how: 'Computes IQR outlier thresholds strictly on the training period, builds lagged targets, moving averages, and cyclical calendar features, runs ACF/PACF diagnostics in Statsmodels, and feeds recursive XGBoost predictions before explaining feature drivers with SHAP.',
                    stack: 'Python, Prophet, XGBoost, Statsmodels, SHAP, Scikit-learn, Pandas, Matplotlib, Seaborn, and pytest.'
                },
                technologies: ['Python', 'Prophet', 'XGBoost', 'Statsmodels', 'SHAP', 'Scikit-learn', 'Pandas', 'pytest', 'Matplotlib', 'Seaborn'],
                domain: 'predictive',
                category: 'Predictive Modeling & ML',
                details: 'Daily retail series forecasting (2022-2024) combining Prophet, recursive XGBoost, Statsmodels ACF/PACF, and SHAP.',
                githubUrl: REPO_BASE + '/tree/main/projects/company-sales-forecasting',
                demoUrl: 'projects/company-sales-forecasting/demo.html',
                docsUrl: 'projects/company-sales-forecasting/Manual.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/02-company-sales-forecasting.svg',
                gallery: [
                    { src: 'assets/img/projects/02-company-sales-forecasting.svg', caption: 'Observed series and recursive XGBoost vs. Prophet forecast' }
                ]
            },
            {
                id: 3,
                caseStudy: {
                    impact: '0.8245 test ROC-AUC on a 10,000-loan portfolio, Platt calibration, and an interactive credit scorecard simulator in the browser.'
                },
                title: 'Credit Scoring System',
                description: 'Credit risk evaluation on 10,000 simulated loan applications. Compares a WOE/IV logistic scorecard against XGBoost and LightGBM, calibrates default probabilities, and includes a Monte Carlo loss model.',
                overview: {
                    what: 'Credit underwriting project scoring loan default probability, expected loss, and population stability over a simulated portfolio.',
                    how: 'Uses a 60/20/20 split, applies Weight of Evidence (WOE) binning, benchmarks logistic scorecards against boosted trees and ensembles, fits Platt calibration on validation, and pairs SHAP/LIME views with a browser dashboard.',
                    stack: 'Python, Pandas, Scikit-learn, XGBoost, LightGBM, SHAP, LIME, Plotly, HTML/JavaScript, and pytest.'
                },
                technologies: ['Python', 'Scikit-learn', 'XGBoost', 'LightGBM', 'SHAP', 'LIME', 'JavaScript', 'Plotly', 'pytest', 'Pandas', 'HTML/CSS'],
                domain: 'predictive',
                category: 'Predictive Modeling & ML',
                details: 'WOE/IV Logistic Scorecard benchmarked against XGBoost and LightGBM on 60/20/20 splits with Platt calibration and HTML dashboard.',
                githubUrl: REPO_BASE + '/tree/main/projects/credit-scoring-system',
                demoUrl: 'projects/credit-scoring-system/credit_scoring_system.html',
                docsUrl: 'projects/credit-scoring-system/Bases_Matematicas.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/03-credit-scoring-system.svg',
                gallery: [
                    { src: 'assets/img/projects/03-credit-scoring-system.svg', caption: 'ROC comparison: WOE Logistic Scorecard vs. GBDT models' }
                ]
            },
            {
                id: 4,
                title: 'Movie Recommendation System',
                description: 'Hybrid Python recommender blending collaborative patterns (TruncatedSVD and cosine item-KNN) with TF-IDF genre/synopsis similarity, cold-start rules, and nDCG@10 evaluation.',
                overview: {
                    what: 'Movie ranking engine suggesting unseen titles while balancing user affinity with genre diversity.',
                    how: 'Combines TruncatedSVD matrix factorization on ratings with TF-IDF metadata vectors, tunes blend weights in cross-validation, applies diversity re-ranking, and scores RMSE, Precision@10, Recall@10, and nDCG@10.',
                    stack: 'Python, Scikit-learn (TruncatedSVD, TfidfVectorizer), SciPy, Pandas, NumPy, and pytest.'
                },
                technologies: ['Python', 'Scikit-learn', 'SciPy', 'Pandas', 'NumPy', 'NLP', 'pytest'],
                domain: 'predictive',
                category: 'Predictive Modeling & ML',
                details: 'Hybrid Scikit-learn recommender (TruncatedSVD, cosine item-KNN, TF-IDF) with CV tuning, diversity rules, and nDCG@10.',
                githubUrl: REPO_BASE + '/tree/main/projects/movie-recommendation-system',
                demoUrl: 'projects/movie-recommendation-system/demo.html',
                docsUrl: 'projects/movie-recommendation-system/Manual.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/04-movie-recommendation-system.svg',
                gallery: [
                    { src: 'assets/img/projects/04-movie-recommendation-system.svg', caption: 'SVD latent space similarity and hybrid blend weights' }
                ]
            },
            {
                id: 5,
                title: 'Review Sentiment Detection',
                description: 'Sentiment classifier for text reviews handling punctuation-scoped negations and comparative clauses, built with unified TF-IDF and soft voting over LinearSVC and MultinomialNB.',
                overview: {
                    what: 'NLP classification tool for sorting positive and negative reviews, including a built-in synthetic mode for offline runs.',
                    how: 'Normalizes UTF-8 input, appends _NEG tags between negation cues and punctuation boundaries, scores word-boundary lexicon orientation, and fits a unified TF-IDF pipeline feeding SVC and Naive Bayes.',
                    stack: 'Python, Scikit-learn (TfidfVectorizer, LinearSVC, MultinomialNB, VotingClassifier), NLTK, and pytest.'
                },
                technologies: ['Python', 'Scikit-learn', 'NLTK', 'NLP', 'Machine Learning', 'pytest'],
                domain: 'predictive',
                category: 'Predictive Modeling & ML',
                details: 'Review sentiment pipeline with punctuation-scoped negation handling, TF-IDF, and soft-voting SVC + MultinomialNB.',
                githubUrl: REPO_BASE + '/tree/main/projects/review-sentiment-detection',
                demoUrl: 'projects/review-sentiment-detection/demo.html',
                docsUrl: 'projects/review-sentiment-detection/Manual.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/05-review-sentiment-detection.svg',
                gallery: [
                    { src: 'assets/img/projects/05-review-sentiment-detection.svg', caption: 'Lexical polarity KDE distribution and negation inversion' }
                ]
            },
            {
                id: 6,
                caseStudy: {
                    impact: 'Learns continuous Lorenz and Rössler dynamics in latent space while preserving Lyapunov exponents and Poincaré cross-sections.'
                },
                title: 'Chaotic Neural Dynamics Model',
                description: 'Physics-inspired simulator that compresses Lorenz and Rössler trajectories via a Keras autoencoder and integrates continuous latent evolution with a Neural ODE in JAX and Diffrax.',
                overview: {
                    what: 'Dynamical systems experiment training neural ODEs to follow chaotic attractors without rapid trajectory collapse.',
                    how: 'Integrates physical Lorenz and Rössler systems, fits feature scaling strictly on training splits, compresses states with a Keras autoencoder, trains continuous latent ODEs via JAX/Diffrax, and checks invariant properties such as Lyapunov exponents and Poincaré sections.',
                    stack: 'Python, JAX, Diffrax, Equinox, Optax, TensorFlow/Keras, SciPy, Matplotlib, Seaborn, Plotly, and pytest.'
                },
                technologies: ['Python', 'JAX', 'Diffrax', 'Equinox', 'Optax', 'TensorFlow', 'Deep Learning', 'Plotly', 'pytest', 'SciPy', 'Matplotlib'],
                domain: 'deep-learning',
                category: 'Deep Learning',
                details: 'Keras autoencoder paired with JAX/Diffrax Neural ODEs for Lorenz and Rössler attractors, Lyapunov metrics, and 3D plots.',
                githubUrl: REPO_BASE + '/tree/main/projects/chaotic-neural-dynamics',
                demoUrl: 'projects/chaotic-neural-dynamics/results/figures/interactive/dashboard.html',
                docsUrl: 'projects/chaotic-neural-dynamics/Manual.pdf',
                downloadUrl: '',
                thumbnail: 'projects/chaotic-neural-dynamics/results/figures/3d/multi_angle_attractor.png',
                gallery: [
                    { src: 'projects/chaotic-neural-dynamics/results/figures/2d/phase_portraits.png', caption: '2D Phase Portraits (Lorenz & Rössler)' },
                    { src: 'projects/chaotic-neural-dynamics/results/figures/3d/multi_angle_attractor.png', caption: 'Multi-Angle 3D Chaotic Attractor' },
                    { src: 'projects/chaotic-neural-dynamics/results/figures/animations/trajectory_growth.gif', caption: 'Animated Trajectory Growth' },
                    { src: 'projects/chaotic-neural-dynamics/results/figures/analysis/error_evolution.png', caption: 'Error Evolution & Predictability Horizon' }
                ]
            },
            {
                id: 7,
                title: 'GPU-Accelerated Neural Networks',
                description: 'Two-view contrastive autoencoder in PyTorch using NT-Xent loss (plus a --no-dl CPU option) to embed unlabeled data with UMAP, cluster with HDBSCAN, and isolate outliers.',
                overview: {
                    what: 'Unsupervised representation learning experiment for dimensionality reduction, density clustering, and anomaly detection without labels.',
                    how: 'Trains a PyTorch contrastive autoencoder across CUDA or CPU, projects bottleneck vectors via UMAP, t-SNE, or PCA, estimates cluster counts using spectral eigengap or HDBSCAN, and flags rare samples with Isolation Forest and LOF.',
                    stack: 'Python, PyTorch, Scikit-learn, SciPy, UMAP-learn, HDBSCAN, Plotly, and pytest.'
                },
                technologies: ['Python', 'PyTorch', 'Deep Learning', 'UMAP', 'HDBSCAN', 'Scikit-learn', 'Plotly', 'pytest', 'SciPy'],
                domain: 'deep-learning',
                category: 'Deep Learning',
                details: 'PyTorch contrastive autoencoder (with CPU --no-dl mode), UMAP projection, HDBSCAN clustering, and outlier detection.',
                githubUrl: REPO_BASE + '/tree/main/projects/gpu-deep-learning',
                demoUrl: 'projects/gpu-deep-learning/demo.html',
                docsUrl: 'projects/gpu-deep-learning/Manual.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/07-gpu-deep-learning.svg',
                gallery: [
                    { src: 'assets/img/projects/07-gpu-deep-learning.svg', caption: 'PCA projection of contrastive latent bottleneck and flagged anomalies' }
                ]
            },
            {
                id: 8,
                title: 'Double Debiased Machine Learning',
                description: 'Causal inference implementation following Chernozhukov et al. (2018) with DoubleML and EconML to estimate treatment effects and heterogeneous CATE curves while removing confounding bias.',
                overview: {
                    what: 'Econometric and causal ML codebase estimating how much a treatment genuinely affects an outcome beyond observed confounding.',
                    how: 'Applies out-of-sample cross-fitting with auxiliary ML regressors predicting both outcome and treatment from control covariates, orthogonalizes residuals under PLR, PLIV, and IRM designs, and checks asymptotic bias in Monte Carlo simulations.',
                    stack: 'Python, DoubleML, EconML (CausalForestDML, LinearDML), Scikit-learn, XGBoost, LightGBM, Matplotlib, Seaborn, and pytest.'
                },
                technologies: ['Python', 'DoubleML', 'EconML', 'Causal Inference', 'Scikit-learn', 'XGBoost', 'LightGBM', 'pytest', 'Pandas', 'Matplotlib'],
                domain: 'causal-xai',
                category: 'Causal Inference & XAI',
                details: 'Causal estimation with DoubleML (PLR, PLIV, IRM), heterogeneous CATE effects in EconML, and Monte Carlo checks.',
                githubUrl: REPO_BASE + '/tree/main/projects/double-debiased-ml',
                demoUrl: 'projects/double-debiased-ml/demo.html',
                docsUrl: 'projects/double-debiased-ml/Manual.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/08-double-debiased-ml.svg',
                gallery: [
                    { src: 'assets/img/projects/08-double-debiased-ml.svg', caption: 'Biased OLS slope vs. orthogonalized DML residual fit' }
                ]
            },
            {
                id: 9,
                caseStudy: {
                    impact: '0.89 AUC, 0.92 SHAP fidelity, and quantified demographic parity gap (0.16), published with an executive PDF report and browser What-If dashboard.'
                },
                title: 'Clinical Risk Explainability & Bias Audit (XAI)',
                description: 'Pre-deployment clinical model audit over simulated ICU records modeled after MIMIC-IV. Trains TabNet (or Random Forest), validates SHAP and LIME faithfulness, generates DiCE counterfactuals, and measures subgroup parity.',
                overview: {
                    what: 'Clinical risk auditing project checking predictive accuracy, explanation consistency, and demographic parity across patient groups.',
                    how: 'Imputes and scales clinical features (including anion gap) after splitting train, validation, and test data. Fits TabNet or Random Forest, checks empirical SHAP/LIME stability, searches feasible DiCE counterfactuals, and outputs a PDF report and web dashboard.',
                    stack: 'Python, PyTorch, TabNet, Scikit-learn, SHAP, LIME, DiCE, ReportLab, React, Plotly, and pytest.'
                },
                technologies: ['Python', 'PyTorch', 'TabNet', 'SHAP', 'LIME', 'DiCE', 'XAI', 'ReportLab', 'React', 'Plotly', 'pytest', 'HTML/CSS'],
                domain: 'causal-xai',
                category: 'Causal Inference & XAI',
                details: 'MIMIC-IV style clinical risk audit combining TabNet/RF, SHAP, LIME, DiCE counterfactuals, fairness metrics, and web dashboard.',
                githubUrl: REPO_BASE + '/tree/main/projects/explainable-ai-audit',
                demoUrl: 'projects/explainable-ai-audit/output/dashboard/xai_dashboard.html',
                docsUrl: 'projects/explainable-ai-audit/output/reports/Informe_Ejecutivo_XAI.pdf',
                downloadUrl: '',
                thumbnail: 'projects/explainable-ai-audit/output/figures/05_shap_summary.png',
                gallery: [
                    { src: 'projects/explainable-ai-audit/output/figures/05_shap_summary.png', caption: 'Global SHAP Feature Summary' },
                    { src: 'projects/explainable-ai-audit/output/figures/06_fairness_metrics.png', caption: 'Subgroup Fairness Audit' },
                    { src: 'projects/explainable-ai-audit/output/figures/01_roc_curve.png', caption: 'Published Report ROC Curve (AUC 0.89)' },
                    { src: 'projects/explainable-ai-audit/output/figures/08_model_comparison.png', caption: 'TabNet vs. Baseline Comparison' }
                ]
            },
            {
                id: 10,
                title: 'MLOps Pipeline in R (Global Happiness)',
                description: 'R workflow orchestrated with targets and renv on a 10-country panel: validates schemas via pointblank, benchmarks glmnet, ranger, and xgboost in tidymodels, monitors KS drift, and exposes a Plumber API.',
                overview: {
                    what: 'R modeling pipeline automating tabular data checks, model comparison, MLflow run tracking, and web serving.',
                    how: 'A targets DAG engineers lagged predictors, enforces data rules in pointblank, benchmarks models in tidymodels, extracts DALEX feature importance, tests covariate shift via Kolmogorov-Smirnov, and serves predictions through Plumber and Shiny.',
                    stack: 'R, renv, targets, tidymodels, pointblank, DALEX, MLflow, Plumber, Shiny, Plotly, Quarto, and testthat.'
                },
                technologies: ['R', 'targets', 'tidymodels', 'Shiny', 'Plumber', 'MLflow', 'pointblank', 'Quarto', 'testthat', 'Plotly'],
                domain: 'causal-xai',
                category: 'Causal Inference & XAI',
                details: 'R workflow with targets, pointblank, tidymodels, DALEX, KS drift monitoring, MLflow, Shiny, and Plumber REST API.',
                githubUrl: REPO_BASE + '/tree/main/projects/mlops-happiness-pipeline',
                demoUrl: 'projects/mlops-happiness-pipeline/reports/validation_report.html',
                docsUrl: '',
                downloadUrl: '',
                thumbnail: 'projects/mlops-happiness-pipeline/plots/model_comparison.png',
                gallery: [
                    { src: 'projects/mlops-happiness-pipeline/plots/model_comparison.png', caption: 'Tidymodels Benchmark Comparison' },
                    { src: 'projects/mlops-happiness-pipeline/plots/variable_importance.png', caption: 'Variable Importance (DALEX)' }
                ]
            },
            {
                id: 11,
                title: 'Manifold Learning & Density Clustering',
                description: 'Python benchmark comparing non-linear embeddings (UMAP, t-SNE, PCA) paired with density and graph clustering (HDBSCAN, DBSCAN, Spectral, GMM) via Hungarian label alignment and Silhouette/ARI scores.',
                overview: {
                    what: 'Unsupervised clustering comparison testing non-convex structures (moons, rings, spirals) where centroid methods like K-Means break down.',
                    how: 'Projects data to 2D/3D, compares density, spectral, and mixture algorithms, aligns predicted clusters using the Hungarian algorithm when ground-truth labels exist, tests resampling stability, and renders 3D Plotly figures.',
                    stack: 'Python, Pandas, Scikit-learn, SciPy, UMAP-learn, HDBSCAN, Plotly, Matplotlib, Seaborn, and pytest.'
                },
                technologies: ['Python', 'Scikit-learn', 'UMAP', 'HDBSCAN', 'SciPy', 'Plotly', 'Matplotlib', 'pytest', 'PCA', 'Clustering', 'Pandas'],
                domain: 'deep-learning',
                category: 'Deep Learning',
                details: 'UMAP/t-SNE/PCA embeddings paired with HDBSCAN, DBSCAN, Spectral clustering, Hungarian alignment, and 3D Plotly views.',
                githubUrl: REPO_BASE + '/tree/main/projects/manifold-density-clustering',
                demoUrl: 'projects/manifold-density-clustering/demo.html',
                docsUrl: 'projects/manifold-density-clustering/Manual.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/11-manifold-density-clustering.svg',
                gallery: [
                    { src: 'assets/img/projects/11-manifold-density-clustering.svg', caption: 'Non-convex manifold clustering: DBSCAN vs. K-Means' }
                ]
            },
            {
                id: 12,
                tier: 'academic',
                title: 'Artificial Ecosystem Simulator',
                description: 'Agent-based 2D ecological simulation on a 200x200 terrain grid in Pygame (plus --headless CLI mode): models predators, herbivores, genetic traits, seasons, and terrain-weighted A* pathfinding.',
                overview: {
                    what: 'Discrete artificial life environment where species forage, evade water and mountains, pass down mutable traits, and adapt across seasonal cycles.',
                    how: 'Updates plant growth, weather, and disease each tick on a cached map; agents navigate obstacles with an admissible octile A* search weighted by terrain cost and spatial cache, running either visually or headlessly.',
                    stack: 'Python, Pygame, custom agent-based simulation, genetic algorithms, A* pathfinding, and pytest.'
                },
                technologies: ['Python', 'Pygame', 'Simulation', 'A* Pathfinding', 'Genetic Algorithms', 'pytest'],
                domain: 'simulation',
                category: 'Simulation & Artificial Modeling',
                details: '2D grid ecosystem in Pygame and --headless CLI with terrain-weighted A* navigation and evolutionary traits.',
                githubUrl: REPO_BASE + '/tree/main/projects/artificial-ecosystem-simulator',
                demoUrl: 'projects/artificial-ecosystem-simulator/demo.html',
                docsUrl: 'projects/artificial-ecosystem-simulator/Manual.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/12-artificial-ecosystem-simulator.svg',
                gallery: [
                    { src: 'assets/img/projects/12-artificial-ecosystem-simulator.svg', caption: 'Population cycles and A* grid navigation' }
                ]
            },
            {
                id: 13,
                tier: 'academic',
                title: 'Civilization Evolutionary Model',
                description: 'Stochastic grid simulation over procedural terrain tracking the expansion and decline of competing cultures under shifting climate and geology, modeling trade, diplomacy, and technology in Python.',
                overview: {
                    what: 'Spatial macro-history simulation in NumPy where rival societies expand across cells while climate, population, and alliances shift.',
                    how: 'Builds vectorized biome and elevation maps in NumPy, steps through climate and resource cycles, expands borders across neighboring cells, updates diplomatic networks with NetworkX, and saves 11 summary plots.',
                    stack: 'Python, NumPy, SciPy, Pandas, NetworkX, Matplotlib, and pytest.'
                },
                technologies: ['Python', 'NumPy', 'SciPy', 'Pandas', 'NetworkX', 'Matplotlib', 'Simulation', 'pytest'],
                domain: 'simulation',
                category: 'Simulation & Artificial Modeling',
                details: 'Grid simulation tracking climate shifts, migrations, diplomatic graphs, and 11 analytical charts.',
                githubUrl: REPO_BASE + '/tree/main/projects/civilization-evolution-model',
                demoUrl: 'projects/civilization-evolution-model/demo.html',
                docsUrl: 'projects/civilization-evolution-model/Manual.pdf',
                downloadUrl: '',
                thumbnail: 'projects/civilization-evolution-model/Resultados/final_spatial_dashboard.png',
                gallery: [
                    { src: 'projects/civilization-evolution-model/Resultados/final_spatial_dashboard.png', caption: 'Spatial Biomes & Civilization Map' },
                    { src: 'projects/civilization-evolution-model/Resultados/final_dashboard.png', caption: 'Evolutionary Metrics Summary' },
                    { src: 'projects/civilization-evolution-model/Resultados/diplomatic_network.png', caption: 'Inter-Civilization Diplomatic Network' },
                    { src: 'projects/civilization-evolution-model/Resultados/territorial_control.png', caption: 'Spatial Territorial Control' }
                ]
            },
            {
                id: 14,
                title: 'BMW Global Sales Analysis (2010–2024)',
                description: 'Python statistical and regression study across 50,000 simulated BMW sales (2010–2024) covering outlier cleaning, depreciation, price elasticity, PCA, K-Means segmentation, and HTML reporting.',
                overview: {
                    what: 'Exploratory and regression analysis of 50,000 simulated BMW sales records, where near-independent predictors produce R² close to 0 and confirm no target leakage.',
                    how: 'Flags IQR outliers, summarizes volume by year, region, and fuel type, tracks depreciation curves, segments the fleet with PCA + K-Means, fits OneHotEncoder pipelines in Scikit-learn, and renders 14 charts plus an HTML report.',
                    stack: 'Python, Pandas, NumPy, SciPy, Scikit-learn, Matplotlib, Seaborn, Plotly, HTML/CSS, and pytest.'
                },
                technologies: ['Python', 'Pandas', 'Scikit-learn', 'SciPy', 'Matplotlib', 'Seaborn', 'Plotly', 'pytest', 'PCA', 'Clustering', 'HTML/CSS'],
                domain: 'statistics',
                category: 'Statistical & Multivariate Analysis',
                details: 'Statistical study over 50,000 BMW sales (2010-2024) featuring PCA, K-Means, depreciation curves, 14 figures, and HTML report.',
                githubUrl: REPO_BASE + '/tree/main/projects/bmw-sales-analysis',
                demoUrl: 'projects/bmw-sales-analysis/reports/BMW_Sales_Report.html',
                docsUrl: '',
                downloadUrl: '',
                thumbnail: 'projects/bmw-sales-analysis/figures/10_market_segmentation.png',
                gallery: [
                    { src: 'projects/bmw-sales-analysis/figures/10_market_segmentation.png', caption: 'K-Means Market Segmentation' },
                    { src: 'projects/bmw-sales-analysis/figures/12_ml_price_prediction.png', caption: 'ML Price Prediction Diagnostics' },
                    { src: 'projects/bmw-sales-analysis/figures/11_depreciation_analysis.png', caption: 'Depreciation Curves by Model' },
                    { src: 'projects/bmw-sales-analysis/figures/14_pca_analysis.png', caption: 'Principal Component Analysis (PCA)' }
                ]
            },
            {
                id: 15,
                tier: 'academic',
                title: 'PCA Analysis – Teno Project',
                description: 'SPSS report condensing 10 soil chemistry measurements across 39 goat-grazing plots in the Teno Peninsula into principal components using Z-scores, KMO/Bartlett tests, and Varimax, Quartimax, and Equamax rotations.',
                overview: {
                    what: 'University statistics report analyzing soil measurements (pH, organic matter, cations, phosphorus, saturation) across 39 Teno plots.',
                    how: 'Standardizes variables to Z-scores, tests Kolmogorov-Smirnov normality and KMO/Bartlett factorability, retains four components via Kaiser (78.2% cumulative variance), and interprets loadings under orthogonal rotations.',
                    stack: 'IBM SPSS Statistics.'
                },
                technologies: ['SPSS', 'PCA', 'Multivariate Statistics'],
                domain: 'statistics',
                category: 'Statistical & Multivariate Analysis',
                details: 'SPSS Principal Component Analysis across 39 Teno soil plots with KMO, Bartlett, Kaiser criterion (78.2%), and rotations.',
                githubUrl: REPO_BASE + '/blob/main/projects/multivariate-reports/ACP_Teno.pdf',
                demoUrl: '',
                docsUrl: 'projects/multivariate-reports/ACP_Teno.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/15-acp-teno.svg',
                gallery: [
                    { src: 'assets/img/projects/15-acp-teno.svg', caption: 'Scree plot & cumulative variance (78.2% across 4 PCs)' }
                ]
            },
            {
                id: 16,
                tier: 'academic',
                title: 'Clustering Analysis – Teno Project (Iris Dataset)',
                description: 'SPSS clustering and ANOVA report: published under the Teno cover template, it evaluates unsupervised separation on the 150-sample Iris dataset using single linkage, Ward dendrograms, K-Means, and ANOVA.',
                overview: {
                    what: 'Cluster analysis study comparing mathematical groupings against true botanical labels across 150 Iris flowers (under the Teno project cover).',
                    how: 'Standardizes petal and sepal measurements, computes Euclidean and Mahalanobis distances, builds hierarchical dendrograms, converges k=3 K-Means, and ranks discriminating features with ANOVA (PETALLEN F=1233.69).',
                    stack: 'IBM SPSS Statistics.'
                },
                technologies: ['SPSS', 'Clustering', 'ANOVA', 'Multivariate Statistics'],
                domain: 'statistics',
                category: 'Statistical & Multivariate Analysis',
                details: 'SPSS cluster and ANOVA report (Teno cover; body evaluates 150 Iris records) with Ward dendrograms, k=3 K-Means, and ANOVA.',
                githubUrl: REPO_BASE + '/blob/main/projects/multivariate-reports/Cluster_Teno.pdf',
                demoUrl: '',
                docsUrl: 'projects/multivariate-reports/Cluster_Teno.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/16-cluster-teno-iris.svg',
                gallery: [
                    { src: 'assets/img/projects/16-cluster-teno-iris.svg', caption: 'K-Means (k=3) clustering on Iris petal & sepal geometry' }
                ]
            },
            {
                id: 17,
                tier: 'academic',
                title: 'Linear Regression – New York Rivers',
                description: 'SPSS multiple linear regression report on nitrogen levels across 20 New York rivers (Ali S. Hadi dataset), modeling adjacent land uses with Forward Selection, Durbin-Watson, and Cook’s distance.',
                overview: {
                    what: 'Environmental regression study identifying how agricultural, forested, commercial/industrial, and residential land shares drive river nitrogen concentration.',
                    how: 'Detects heavy multicollinearity in the full model (VIF up to 16.73), isolates FORESTAL and COMIND via Forward Selection (adj. R² 0.657), and verifies residual normality, Durbin-Watson (1.507), and influential points.',
                    stack: 'IBM SPSS Statistics.'
                },
                technologies: ['SPSS', 'Regression', 'Multivariate Statistics'],
                domain: 'statistics',
                category: 'Statistical & Multivariate Analysis',
                details: 'Multiple regression in SPSS across 20 New York rivers using Forward Selection, VIF checks, Durbin-Watson, and Cook distance.',
                githubUrl: REPO_BASE + '/blob/main/projects/multivariate-reports/Regresion_Lineal_Rios_Nueva_York.pdf',
                demoUrl: '',
                docsUrl: 'projects/multivariate-reports/Regresion_Lineal_Rios_Nueva_York.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/17-regresion-rios-ny.svg',
                gallery: [
                    { src: 'assets/img/projects/17-regresion-rios-ny.svg', caption: 'Forward Selection OLS fit (nitrogen vs. industrial land use)' }
                ]
            },
            {
                id: 18,
                tier: 'academic',
                title: 'Clustering Analysis – New York Rivers',
                description: 'SPSS and R presentation grouping 20 New York rivers across five hierarchical linkages, Elbow/Silhouette selection in factoextra (k=2), K-Means, PCA projections, and ANOVA.',
                overview: {
                    what: 'Multivariate river segmentation project grouping 20 basins by nitrogen levels and surrounding land use to highlight urban outliers.',
                    how: 'Standardizes five numeric features, compares Elbow and Silhouette scores in R to select k=2, projects onto PCA showing River 5 isolated from rural rivers, and validates separation via ANOVA (RESIDENCIAL F=479.50).',
                    stack: 'IBM SPSS Statistics and R (factoextra, 3D graphics).'
                },
                technologies: ['SPSS', 'R', 'Clustering', 'PCA', 'Multivariate Statistics'],
                domain: 'statistics',
                category: 'Statistical & Multivariate Analysis',
                details: 'SPSS & R clustering across 20 New York rivers: 5 linkages, k=2 Elbow/Silhouette, PCA isolating River 5, and ANOVA.',
                githubUrl: REPO_BASE + '/blob/main/projects/multivariate-reports/Cluster_Rios_Nueva_York.pdf',
                demoUrl: '',
                docsUrl: 'projects/multivariate-reports/Cluster_Rios_Nueva_York.pdf',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/18-cluster-rios-ny.svg',
                gallery: [
                    { src: 'assets/img/projects/18-cluster-rios-ny.svg', caption: 'PCA biplot isolating urban River 5 from rural basins' }
                ]
            },
            {
                id: 19,
                title: 'International Football Dashboard',
                description: 'Power BI workbook (.pbix) spanning 19 report pages and 45 visuals on historical national-team matches. Tracks annual scores, World Cup/Euro performance, and goal averages with DAX measures.',
                overview: {
                    what: 'Power BI Desktop workbook built for exploring historical international football match records across competitive tournaments and friendlies.',
                    how: 'Models international match tables and defines custom DAX measures tracking win rates with and without friendlies, goals scored/conceded per match, and home-vs-away splits over 19 interactive tabs.',
                    stack: 'Power BI Desktop, DAX, and Power Query.'
                },
                technologies: ['Power BI', 'DAX', 'Power Query', 'BI'],
                domain: 'bi',
                category: 'Business Intelligence',
                details: 'Power BI (.pbix) workbook with 19 pages, 45 visuals, and custom DAX measures covering international match history.',
                githubUrl: REPO_BASE + '/blob/main/projects/powerbi-dashboards/FutbolInternacional.pbix',
                demoUrl: '',
                docsUrl: '',
                downloadUrl: 'projects/powerbi-dashboards/FutbolInternacional.pbix',
                thumbnail: 'assets/img/projects/19-powerbi-futbol.svg',
                gallery: [
                    { src: 'assets/img/projects/19-powerbi-futbol.svg', caption: 'DAX national team ranking metrics & scoring efficiency' }
                ]
            },
            {
                id: 20,
                title: 'Book Analytics Dashboard',
                description: 'Power BI workbook (.pbix) with 6 report pages and 15 visuals examining publishing datasets. Compares page count, publication year, genre, and average reader ratings.',
                overview: {
                    what: 'Power BI dashboard designed to inspect book catalogs across length, release year, and literary category.',
                    how: 'Connects tabular book records with cross-filtered slicers across six report pages using scatter charts, yearly rating averages, and Power BI built-in aggregations.',
                    stack: 'Power BI Desktop, DAX, and Power Query.'
                },
                technologies: ['Power BI', 'DAX', 'Power Query', 'Data Visualization'],
                domain: 'bi',
                category: 'Business Intelligence',
                details: 'Power BI (.pbix) workbook with 6 pages, 15 visuals, and cross-filtered slicers across book catalogs.',
                githubUrl: REPO_BASE + '/blob/main/projects/powerbi-dashboards/Libros.pbix',
                demoUrl: '',
                docsUrl: '',
                downloadUrl: 'projects/powerbi-dashboards/Libros.pbix',
                thumbnail: 'assets/img/projects/20-powerbi-libros.svg',
                gallery: [
                    { src: 'assets/img/projects/20-powerbi-libros.svg', caption: 'Page count vs. average rating across publishing categories' }
                ]
            },
            {
                id: 21,
                tier: 'academic',
                title: 'LOESS Modeling, Clustering & PCA',
                description: 'Applied R script covering OLS and LOESS regression, normality diagnostics, PCA stability across 1,000 Bootstrap resamples, five dendrograms, K-Medoids/K-Means selection, and 3D Plotly charts.',
                overview: {
                    what: 'Statistical R script runnable on user datasets or its built-in synthetic sample to inspect regression assumptions, dimension reduction, and cluster selection.',
                    how: 'Fits OLS diagnostics (ANOVA, VIF, Shapiro-Wilk, Breusch-Pagan, Cook), fits tricubic LOESS smoothers, runs KMO/Bartlett plus Bootstrap PCA checks, and compares five hierarchical linkages, PAM, and K-Means.',
                    stack: 'R (car, lmtest, psych, FactoMineR, boot, cluster, factoextra, ggplot2, and Plotly).'
                },
                technologies: ['R', 'FactoMineR', 'factoextra', 'ggplot2', 'Plotly', 'Statistics', 'LOESS', 'PCA', 'Clustering'],
                domain: 'statistics',
                category: 'Statistical & Multivariate Analysis',
                details: 'R script covering OLS diagnostics, LOESS curves, Bootstrap PCA stability, 5 linkages, PAM/K-Means, and 3D Plotly plots.',
                githubUrl: REPO_BASE + '/blob/main/projects/r-statistical-modeling/modelado_loess_clustering_pca.R',
                demoUrl: 'projects/r-statistical-modeling/demo.html',
                docsUrl: '',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/21-r-loess-clustering-pca.svg',
                gallery: [
                    { src: 'assets/img/projects/21-r-loess-clustering-pca.svg', caption: 'Tricubic LOESS curve vs. linear regression baseline' }
                ]
            },
            {
                id: 22,
                tier: 'academic',
                title: 'LOESS Regression, Bootstrap & PCA',
                description: 'R inference script focused on nonlinear curves and collinearity: benchmarks stepAIC against LOESS smoothing, computes 95% Bootstrap confidence intervals, and applies GPArotation factor rotations.',
                overview: {
                    what: 'R modeling script checking coefficient stability and latent factors when simple linear regression falls short.',
                    how: 'Loads CSV data or a seeded synthetic sample, runs bidirectional stepAIC with VIF checks, builds 95% confidence intervals from 1,000 Bootstrap replicates, compares linear vs. LOESS fits in ggplot2, and rotates factors (Varimax, Quartimax, Equamax).',
                    stack: 'R (MASS, boot, GPArotation, psych, FactoMineR, factoextra, ggplot2, and Plotly).'
                },
                technologies: ['R', 'FactoMineR', 'ggplot2', 'Plotly', 'Statistics', 'LOESS', 'Bootstrap', 'PCA'],
                domain: 'statistics',
                category: 'Statistical & Multivariate Analysis',
                details: 'R script featuring stepAIC, VIF checks, 95% Bootstrap intervals, LOESS curves, and Varimax/Quartimax/Equamax rotations.',
                githubUrl: REPO_BASE + '/blob/main/projects/r-statistical-modeling/regresion_loess_bootstrap_pca.R',
                demoUrl: 'projects/r-statistical-modeling/demo.html',
                docsUrl: '',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/22-r-loess-bootstrap-pca.svg',
                gallery: [
                    { src: 'assets/img/projects/22-r-loess-bootstrap-pca.svg', caption: 'Bootstrap 95% CI distribution of regression slope estimates' }
                ]
            },
            {
                id: 23,
                title: 'Facility Location Optimization (MILP)',
                description: 'Operations research script in Python deciding which warehouses to open and how to assign customers at minimum cost across Uncapacitated, Capacitated, and p-Median MILP models in OR-Tools CBC and NetworkX.',
                overview: {
                    what: 'Facility location optimizer balancing fixed warehouse opening costs against customer transport costs.',
                    how: 'Formulates binary opening variables and continuous flow allocations across three MILP formulations, solves to verified optimality via the CBC solver, and plots the resulting bipartite network.',
                    stack: 'Python, Google OR-Tools (pywraplp / CBC), NumPy, NetworkX, Matplotlib, and pytest.'
                },
                technologies: ['Python', 'OR-Tools', 'MILP', 'NetworkX', 'NumPy', 'Matplotlib', 'pytest'],
                domain: 'optimization',
                category: 'Optimization',
                details: 'Python MILP solver with OR-Tools CBC (Uncapacitated, Capacitated, p-Median) and NetworkX bipartite plotting.',
                githubUrl: REPO_BASE + '/blob/main/projects/python-route-optimization/facility_location_optimization.py',
                demoUrl: 'projects/python-route-optimization/demo.html',
                docsUrl: '',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/23-facility-location-milp.svg',
                gallery: [
                    { src: 'assets/img/projects/23-facility-location-milp.svg', caption: 'Optimal MILP bipartite warehouse-to-customer assignment graph' }
                ]
            },
            {
                id: 24,
                title: 'CDARP-TW Route Optimization',
                description: 'On-demand vehicle routing solver for the Capacitated Dial-a-Ride Problem with Time Windows (CDARP-TW). Enforces pickup-delivery precedence and capacity bounds via OR-Tools Constraint Programming.',
                overview: {
                    what: 'Python routing model coordinating paired pickup and delivery requests under fleet capacity and time-window constraints.',
                    how: 'Builds feasible distance and time matrices from a depot, constrains pywrapcp routes so every pickup precedes its delivery on the same vehicle, bounds onboard load, and plots the optimal paths.',
                    stack: 'Python, Google OR-Tools (pywrapcp RoutingModel), NumPy, Matplotlib, and pytest.'
                },
                technologies: ['Python', 'OR-Tools', 'Constraint Programming', 'NumPy', 'Matplotlib', 'Optimization', 'pytest'],
                domain: 'optimization',
                category: 'Optimization',
                details: 'CDARP-TW solver in OR-Tools pywrapcp enforcing pickup-delivery precedence, vehicle capacity, time windows, and route plotting.',
                githubUrl: REPO_BASE + '/blob/main/projects/python-route-optimization/cdarp_tw_route_optimization.py',
                demoUrl: 'projects/python-route-optimization/demo.html',
                docsUrl: '',
                downloadUrl: '',
                thumbnail: 'assets/img/projects/24-cdarp-tw-routing.svg',
                gallery: [
                    { src: 'assets/img/projects/24-cdarp-tw-routing.svg', caption: 'Vehicle routes meeting capacity and time-window limits' }
                ]
            },
            {
                id: 25,
                featured: true,
                featuredRank: 1,
                caseStudy: {
                    impact: '€1,356,003 analyzed across 2,874 clean orders (45 duplicates and 12 negative lines filtered), passing all 7 SQL/pytest data quality checks.'
                },
                title: 'E-Commerce SQL Analytics',
                description: 'Relational SQLite and Python pipeline that deduplicates raw orders, tracks monthly revenue via Window Functions, computes cohort retention and RFM segments, and passes 7 pytest quality assertions.',
                overview: {
                    what: 'SQL analytics project over simulated customer, product, and order tables turning messy exports into clean revenue and retention reporting.',
                    how: 'Loads CSV exports into SQLite and executes five SQL modules: ROW_NUMBER() deduplication and region cleanup; monthly revenue with LAG() growth and 3M moving averages; M0–M6 cohort retention; NTILE(4) RFM scoring; and 7 automated checks before writing an HTML/SVG report.',
                    stack: 'SQL (SQLite, CTEs & window functions), Python, Pandas, NumPy, pytest, and HTML/SVG.'
                },
                technologies: ['SQL', 'SQLite', 'Python', 'Pandas', 'Window Functions', 'Cohort Analysis', 'RFM', 'pytest', 'HTML/CSS'],
                domain: 'bi',
                category: 'Business Intelligence & SQL',
                details: 'SQLite pipeline with ROW_NUMBER(), LAG/SUM OVER, M0-M6 cohorts, NTILE(4) RFM, 7 data checks, and HTML/SVG report.',
                githubUrl: REPO_BASE + '/tree/main/projects/sql-ecommerce-analytics',
                demoUrl: 'projects/sql-ecommerce-analytics/reports/sql_analytics_report.html',
                docsUrl: '',
                downloadUrl: '',
                thumbnail: 'projects/sql-ecommerce-analytics/figures/monthly_revenue_trend.svg',
                gallery: [
                    { src: 'projects/sql-ecommerce-analytics/figures/monthly_revenue_trend.svg', caption: 'Monthly revenue & 3-month rolling average' },
                    { src: 'projects/sql-ecommerce-analytics/figures/rfm_segmentation.svg', caption: 'Revenue share by RFM customer segment' },
                    { src: 'projects/sql-ecommerce-analytics/figures/cohort_retention.svg', caption: 'Average cohort retention curve (M0–M6)' }
                ]
            },
            {
                id: 26,
                featured: true,
                featuredRank: 5,
                caseStudy: {
                    impact: '96.2% precision, 100% recall, and 0.980 F1 on held-out test trips (€11,156 estimated excess diesel) plus an interactive Route A vs. B calculator.'
                },
                title: 'Logistics Fleet Analytics & Route Optimization',
                description: 'Freight analytics study across 1,500 road trips predicting expected fuel consumption via Gradient Boosting, flagging diesel anomalies with Isolation Forest, and comparing toll vs. non-toll routes live.',
                overview: {
                    what: 'Fleet analytics project pairing a Python diesel anomaly detector with an interactive web calculator for side-by-side route margin analysis.',
                    how: 'Splits 1,500 trips 70/30 stratified without leakage, trains Huber Gradient Boosting to estimate baseline fuel burn from distance, load, grade, and speed (R² 0.990, MAE 7.1 L), scores test residuals with Isolation Forest (F1 0.980), and exposes net margin, cost/km, and CO₂ comparisons in the browser.',
                    stack: 'Python, Pandas, NumPy, Scikit-learn (GradientBoostingRegressor, IsolationForest), HTML/JavaScript, and pytest.'
                },
                technologies: ['Python', 'Scikit-learn', 'Pandas', 'Machine Learning', 'JavaScript', 'HTML/CSS', 'pytest'],
                domain: 'predictive',
                category: 'Predictive Modeling & ML',
                details: 'Huber GBR + Isolation Forest over 1,500 trips (0.980 test F1) paired with a live Route A vs. B web calculator.',
                githubUrl: REPO_BASE + '/tree/main/projects/logistics-fleet-analytics',
                demoUrl: 'projects/logistics-fleet-analytics/calculator/index.html',
                docsUrl: '',
                downloadUrl: '',
                thumbnail: 'projects/logistics-fleet-analytics/figures/fuel_anomalies.svg',
                gallery: [
                    { src: 'projects/logistics-fleet-analytics/figures/fuel_anomalies.svg', caption: 'Flagged fuel consumption anomalies (GBR + Isolation Forest)' },
                    { src: 'projects/logistics-fleet-analytics/figures/route_profitability.svg', caption: 'Net margin (%) and cost per km by corridor' }
                ]
            },
            {
                id: 27,
                featured: true,
                featuredRank: 2,
                caseStudy: {
                    impact: '€965,568 net revenue (71.8% gross margin) across 8,691 clean orders, 347 duplicates removed, and 8/8 DQ assertions PASS.'
                },
                title: 'Analytics Engineering with dbt & DuckDB/SQL',
                description: 'Layered dbt project using Jinja source()/ref() macros (staging, intermediate, and 3 marts: MRR/churn, LTV:CAC & plan tiers) over multi-currency EUR/USD/GBP data with 8 DQ tests.',
                overview: {
                    what: 'Modern Analytics Engineering architecture turning raw retail and subscription exports into tested, executive-ready business marts.',
                    how: 'Declares sources in sources.yml and links models via ref() (plus optional --live-fx from Frankfurter API). Builds staging deduplication views, FX-converted intermediate orders, and 3 marts (monthly, channel & Starter/Growth/Scale tiers; best channel: Referral 20.4x vs. Paid Search 2.2x) with CSV downloads and light/dark mode.',
                    stack: 'dbt (Jinja source/ref), DuckDB / SQLite, SQL (CTEs & Window Functions), Python, Pandas, NumPy, YAML, and pytest.'
                },
                technologies: ['dbt', 'DuckDB', 'SQL', 'SQLite', 'Python', 'Pandas', 'YAML', 'pytest', 'HTML/CSS'],
                domain: 'bi',
                category: 'Business Intelligence & SQL',
                details: 'Staging/intermediate/3 marts dbt Jinja layers, EUR/USD/GBP FX conversion, LTV:CAC unit economics, 8 DQ tests, and interactive SQL explorer.',
                githubUrl: REPO_BASE + '/tree/main/projects/retail-dbt-analytics',
                demoUrl: 'projects/retail-dbt-analytics/demo.html',
                docsUrl: '',
                downloadUrl: '',
                thumbnail: 'projects/retail-dbt-analytics/figures/mrr_margin_trend.svg',
                gallery: [
                    { src: 'projects/retail-dbt-analytics/figures/mrr_margin_trend.svg', caption: 'Monthly net revenue (EUR), 3M rolling average & gross margin' },
                    { src: 'projects/retail-dbt-analytics/figures/channel_ltv_cac.svg', caption: 'Channel unit economics: gross-profit LTV vs. CAC' },
                    { src: 'projects/retail-dbt-analytics/figures/dq_lineage_summary.svg', caption: 'Raw → staging → intermediate → marts lineage & 8/8 DQ audit' }
                ]
            },
            {
                id: 28,
                featured: true,
                featuredRank: 3,
                caseStudy: {
                    impact: 'SHIP decision (N = 28,000): +1.08 pp lift (p = 0.00023), CUPED -27.5% RPV variance, Novelty STABLE, and €1,173,081/yr impact.'
                },
                title: 'Product A/B Testing & Experimentation',
                description: 'Checkout redesign experiment (14 days, N = 28,000): power sizing, SRM, z-test, bootstrap (4,000), Bayesian posterior, CUPED (-27.5% variance), Novelty Check & Holm-Bonferroni.',
                overview: {
                    what: 'Product experimentation framework built to decide rigorously whether to ship, iterate, or hold a simplified 1-page checkout flow.',
                    how: 'Checks randomization via chi-square SRM, estimates conversion lift (z-test, bootstrap & Bayes P(B > A)), runs unbiased CUPED on RPV using 90d pre-experiment spend (-27.5% variance), compares Week 1 vs Week 2 stability, checks guardrails against practical thresholds, and adjusts segments with Holm-Bonferroni. Includes 3-preset live calculator.',
                    stack: 'Python, SciPy, Pandas, NumPy, HTML/JavaScript, SVG, and pytest.'
                },
                technologies: ['Python', 'A/B Testing', 'SciPy', 'Pandas', 'NumPy', 'CUPED', 'JavaScript', 'pytest', 'HTML/CSS'],
                domain: 'statistics',
                category: 'Statistics & Experimentation',
                details: 'Full A/B workflow with SRM, power analysis, bootstrap, Bayes, CUPED, 14-day trajectory (novelty check), Holm-Bonferroni, and live calculator.',
                githubUrl: REPO_BASE + '/tree/main/projects/ab-testing-experimentation',
                demoUrl: 'projects/ab-testing-experimentation/demo.html',
                docsUrl: '',
                downloadUrl: '',
                thumbnail: 'projects/ab-testing-experimentation/figures/ab_lift_ci.svg',
                gallery: [
                    { src: 'projects/ab-testing-experimentation/figures/ab_lift_ci.svg', caption: 'Conversion lift forest plot & 95% CI across segments' },
                    { src: 'projects/ab-testing-experimentation/figures/daily_trajectory.svg', caption: '14-day cumulative trajectory & novelty check (W1 vs W2)' },
                    { src: 'projects/ab-testing-experimentation/figures/bootstrap_posterior.svg', caption: 'Bootstrap lift distribution & Bayesian P(B > A)' },
                    { src: 'projects/ab-testing-experimentation/figures/power_mde_curve.svg', caption: 'Required sample size vs. relative MDE curve' }
                ]
            },
            {
                id: 29,
                featured: true,
                featuredRank: 4,
                caseStudy: {
                    impact: '€678,096 across 3,415 orders (25.9% margin, 11.7 pp regional spread), conditional-formatted Excel pack, 18 DAX measures, and 1-page PDF.'
                },
                title: 'Executive Excel + Power BI Pack (Retail Iberia)',
                description: 'Business P&L deliverable with live-formula Excel workbook (.xlsx with conditional formatting & native charts), Power BI kit (18 DAX measures, Power Query M, star schema & RLS), and executive PDF.',
                overview: {
                    what: 'Commercial and financial reporting pack diagnosing budget variance, regional mix/discount margin erosion (11.7 pp spread), and ABC Pareto SKU profit concentration.',
                    how: 'Builds a UTF-8 star schema (Cataluña, Andalucía, Electrónica), a 6-sheet .xlsx workbook with live formulas, CellIs/DataBar conditional formatting and DQ checks, a 1-page executive PDF, DAX & Power Query M scripts, and a cross-filtered Year/Category interactive web preview.',
                    stack: 'Excel (.xlsx), openpyxl, Power BI, DAX, Power Query (M), Python, Pandas, PDF, and pytest.'
                },
                technologies: ['Excel', 'Power BI', 'DAX', 'Power Query', 'Python', 'openpyxl', 'Pandas', 'pytest', 'HTML/CSS'],
                domain: 'bi',
                category: 'Business Intelligence & SQL',
                details: 'Retail Iberia pack with downloadable .xlsx (SUMIFS/IFERROR, conditional formatting & 2 charts), 18 DAX measures, Power Query M, and PDF.',
                githubUrl: REPO_BASE + '/tree/main/projects/retail-bi-excel-pack',
                demoUrl: 'projects/retail-bi-excel-pack/demo.html',
                docsUrl: 'projects/retail-bi-excel-pack/reports/Resumen_Ejecutivo_Retail_BI.pdf',
                downloadUrl: 'projects/retail-bi-excel-pack/output/Retail_Executive_KPI_Pack.xlsx',
                thumbnail: 'projects/retail-bi-excel-pack/figures/revenue_vs_budget.svg',
                gallery: [
                    { src: 'projects/retail-bi-excel-pack/figures/revenue_vs_budget.svg', caption: 'Monthly actual revenue vs. budget (EUR)' },
                    { src: 'projects/retail-bi-excel-pack/figures/region_margin_mix.svg', caption: 'Budget variance & gross margin by region' },
                    { src: 'projects/retail-bi-excel-pack/figures/pareto_abc_profit.svg', caption: 'ABC Pareto cumulative gross profit curve by SKU' }
                ]
            }
        ]
    };
})();
