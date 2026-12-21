# Manuel Verdejo García — Data Science, BI & ML Portfolio

[![Portfolio Live](https://img.shields.io/badge/Portfolio-manuelverdejo.github.io-ea580c?style=flat-square&logo=githubpages&logoColor=white)](https://manuelverdejo.github.io/)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Manuel%20Verdejo-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/manuel-verdejo-garc%C3%ADa-8483b7260)
[![Stack](https://img.shields.io/badge/Stack-Python%20%7C%20R%20%7C%20Power%20BI%20%7C%20SQL-1f2533?style=flat-square)](#)

Interactive portfolio and technical repository of **Manuel Verdejo García** (Mathematician & Data Analyst). Covers end-to-end projects in **Business Intelligence (Power BI / DAX)**, **Predictive Machine Learning**, **Deep Learning & Chaotic Systems (JAX / Diffrax)**, **Causal Inference & Explainable AI (XAI)**, **MLOps (R / targets / Shiny)**, **Multi-Agent Simulation**, **Multivariate Statistics**, and **Operations Research Optimization**.

🌐 **Live Website:** [manuelverdejo.github.io](https://manuelverdejo.github.io/) · [English Version](https://manuelverdejo.github.io/index_en.html)

---

## Repository Structure

```text
manuelverdejo.github.io/
├── .github/workflows/validate.yml # Automated CI link, syntax & pytest suite
├── index.html                     # Portfolio UI (ES)
├── index_en.html                  # Portfolio UI (EN)
├── css/styles.css                 # Shared responsive dark/light theme styles
├── js/
│   ├── app.js                     # Filtering, featured showcase, galleries, shareable URLs & modals
│   └── data/
│       ├── projects.js            # Structured metadata for all 30 projects (ES & EN)
│       └── certificates.js        # Structured metadata for all 63 credentials (ES & EN)
├── assets/img/og-image.jpg        # Social preview banner
├── cv/                            # Official CVs (Spanish & English)
├── certificates/                  # 63 verified PDF credentials organized into 7 tracks
├── projects/                      # 24 documented project folders (30 projects)
├── scripts/validate_portfolio.py  # Automated hygiene, link & syntax validator
├── robots.txt & sitemap.xml       # Search engine indexing metadata
└── LICENSE                        # MIT License
```

---

## Projects Catalog (30 Projects)

### Data Analysis, AutoML, SQL & Predictive ML
| # | Project | Stack | Code / Folder | Live / Report |
| :-: | :--- | :--- | :--- | :--- |
| 25 | **SQL & Analytics Engineering — E-Commerce** | SQL, SQLite, Window Functions, Cohort & RFM | [`projects/sql-ecommerce-analytics`](projects/sql-ecommerce-analytics/README.md) | [Live SQL Report](projects/sql-ecommerce-analytics/reports/sql_analytics_report.html) |
| 27 | **Retail Analytics Engineering (dbt + DuckDB/SQL)** | dbt, DuckDB, SQLite, Multi-Currency, Churn & LTV:CAC | [`projects/retail-dbt-analytics`](projects/retail-dbt-analytics/README.md) | [Interactive Demo](projects/retail-dbt-analytics/demo.html) |
| 28 | **Product A/B Testing & Experimentation** | Python, SciPy, SRM, Bootstrap, Bayes, Holm-Bonferroni | [`projects/ab-testing-experimentation`](projects/ab-testing-experimentation/README.md) | [Live Calculator](projects/ab-testing-experimentation/demo.html) |
| 29 | **Retail Iberia — Executive Excel + Power BI Pack** | Excel (`.xlsx`), openpyxl, DAX, Power Query M, PDF | [`projects/retail-bi-excel-pack`](projects/retail-bi-excel-pack/README.md) | [Interactive Demo](projects/retail-bi-excel-pack/demo.html) · [Excel Pack](projects/retail-bi-excel-pack/output/Retail_Executive_KPI_Pack.xlsx) |
| 26 | **Logistics Fleet Analytics & Route Optimization** | Python, Gradient Boosting, Isolation Forest, JS | [`projects/logistics-fleet-analytics`](projects/logistics-fleet-analytics/README.md) | [Route Calculator](projects/logistics-fleet-analytics/calculator/index.html) |
| 00 | **EDA Master PRO** | JS (ES6+), Arquero, Vega-Lite, Plotly | [`projects/eda-master-pro`](projects/eda-master-pro/README.md) | [Live App](projects/eda-master-pro/index.html) · [Manual](projects/eda-master-pro/Manual.pdf) |
| 01 | **House Price Prediction** | Python, Scikit-learn, XGBoost, LightGBM | [`projects/house-price-prediction`](projects/house-price-prediction/README.md) | [Manual](projects/house-price-prediction/Manual.pdf) |
| 02 | **Company Sales Forecasting** | Python, Prophet, XGBoost, SHAP, Statsmodels | [`projects/company-sales-forecasting`](projects/company-sales-forecasting/README.md) | [Manual](projects/company-sales-forecasting/Manual.pdf) |
| 03 | **Credit Scoring System** | Python, LR, XGBoost, LightGBM, SHAP, LIME | [`projects/credit-scoring-system`](projects/credit-scoring-system/README.md) | [Dashboard](projects/credit-scoring-system/credit_scoring_system.html) · [Math PDF](projects/credit-scoring-system/Bases_Matematicas.pdf) |
| 04 | **Movie Recommendation System** | Python, Scikit-learn (TruncatedSVD, KNN, TF-IDF) | [`projects/movie-recommendation-system`](projects/movie-recommendation-system/README.md) | [Manual](projects/movie-recommendation-system/Manual.pdf) |
| 05 | **Review Sentiment Detection (ABSA)** | Python, NLTK, Scikit-learn, VotingClassifier | [`projects/review-sentiment-detection`](projects/review-sentiment-detection/README.md) | [Manual](projects/review-sentiment-detection/Manual.pdf) |

### Deep Learning & Manifold Learning
| # | Project | Stack | Code / Folder | Docs |
| :-: | :--- | :--- | :--- | :--- |
| 06 | **Chaotic Neural Dynamics (Autoencoder + Neural ODE)** | Python, JAX, Diffrax, Equinox, Keras | [`projects/chaotic-neural-dynamics`](projects/chaotic-neural-dynamics/README.md) | [Manual](projects/chaotic-neural-dynamics/Manual.pdf) |
| 07 | **GPU-Accelerated Unsupervised Deep Learning** | Python, PyTorch, Autoencoders, UMAP, HDBSCAN | [`projects/gpu-deep-learning`](projects/gpu-deep-learning/README.md) | [Manual](projects/gpu-deep-learning/Manual.pdf) |
| 11 | **Manifold Learning & Density Clustering** | Python, UMAP, PCA, HDBSCAN, Plotly | [`projects/manifold-density-clustering`](projects/manifold-density-clustering/README.md) | [Manual](projects/manifold-density-clustering/Manual.pdf) |

### Causal Inference, XAI & MLOps
| # | Project | Stack | Code / Folder | Live / Report |
| :-: | :--- | :--- | :--- | :--- |
| 08 | **Double / Debiased Machine Learning** | Python, DoubleML, EconML, Scikit-learn | [`projects/double-debiased-ml`](projects/double-debiased-ml/README.md) | [Manual](projects/double-debiased-ml/Manual.pdf) |
| 09 | **Explainable AI (XAI) Audit Pipeline (MIMIC-IV)** | Python, TabNet, SHAP, LIME, DiCE, React | [`projects/explainable-ai-audit`](projects/explainable-ai-audit/README.md) | [Dashboard](projects/explainable-ai-audit/output/dashboard/xai_dashboard.html) · [Executive PDF](projects/explainable-ai-audit/output/reports/Informe_Ejecutivo_XAI.pdf) |
| 10 | **Global Happiness MLOps Pipeline** | R, targets, tidymodels, Shiny, Plumber, MLflow | [`projects/mlops-happiness-pipeline`](projects/mlops-happiness-pipeline/README.md) | [Validation Report](projects/mlops-happiness-pipeline/reports/validation_report.html) |

### Simulation & Artificial Modeling
| # | Project | Stack | Code / Folder | Docs |
| :-: | :--- | :--- | :--- | :--- |
| 12 | **Artificial Ecosystem Simulator** | Python, Pygame, A* Pathfinding, Genetics | [`projects/artificial-ecosystem-simulator`](projects/artificial-ecosystem-simulator/README.md) | [Manual](projects/artificial-ecosystem-simulator/Manual.pdf) |
| 13 | **Procedural Civilization Evolutionary Model** | Python, NumPy, SciPy, Matplotlib | [`projects/civilization-evolution-model`](projects/civilization-evolution-model/README.md) | [Manual](projects/civilization-evolution-model/Manual.pdf) |

### Multivariate Statistics, Business Intelligence & Optimization
| # | Project | Stack | Code / Folder | Report / File |
| :-: | :--- | :--- | :--- | :--- |
| 14 | **BMW Global Sales Analysis (2010–2024)** | Python, PCA, Clustering, Regression | [`projects/bmw-sales-analysis`](projects/bmw-sales-analysis/README.md) | [HTML Report](projects/bmw-sales-analysis/reports/BMW_Sales_Report.html) |
| 15 | **PCA Analysis – Proyecto Teno** | SPSS, PCA, Multivariate Analysis | [`projects/multivariate-reports`](projects/multivariate-reports/README.md) | [PDF Report](projects/multivariate-reports/ACP_Teno.pdf) |
| 16 | **Clustering Analysis – Proyecto Teno (Iris Dataset)** | SPSS, Clustering, ANOVA | [`projects/multivariate-reports`](projects/multivariate-reports/README.md) | [PDF Report](projects/multivariate-reports/Cluster_Teno.pdf) |
| 17 | **Linear Regression – New York Rivers** | SPSS, Linear Regression | [`projects/multivariate-reports`](projects/multivariate-reports/README.md) | [PDF Report](projects/multivariate-reports/Regresion_Lineal_Rios_Nueva_York.pdf) |
| 18 | **Clustering Analysis – New York Rivers** | SPSS, R, Clustering, PCA | [`projects/multivariate-reports`](projects/multivariate-reports/README.md) | [PDF Report](projects/multivariate-reports/Cluster_Rios_Nueva_York.pdf) |
| 19 | **International Football Dashboard** | Power BI, DAX (19 pages, 45 visuals) | [`projects/powerbi-dashboards`](projects/powerbi-dashboards/README.md) | [PBIX File](projects/powerbi-dashboards/FutbolInternacional.pbix) |
| 20 | **Book Analytics Dashboard** | Power BI (6 pages, 15 visuals) | [`projects/powerbi-dashboards`](projects/powerbi-dashboards/README.md) | [PBIX File](projects/powerbi-dashboards/Libros.pbix) |
| 21 | **LOESS Modeling, Clustering & PCA** | R, LOESS, Bootstrap, PCA, Plotly | [`projects/r-statistical-modeling`](projects/r-statistical-modeling/README.md) | [R Script](projects/r-statistical-modeling/modelado_loess_clustering_pca.R) |
| 22 | **LOESS Regression, Bootstrap & PCA** | R, LOESS, Bootstrap, PCA | [`projects/r-statistical-modeling`](projects/r-statistical-modeling/README.md) | [R Script](projects/r-statistical-modeling/regresion_loess_bootstrap_pca.R) |
| 23 | **Facility Location Optimization (MILP)** | Python, Google OR-Tools, NetworkX | [`projects/python-route-optimization`](projects/python-route-optimization/README.md) | [Python Script](projects/python-route-optimization/facility_location_optimization.py) |
| 24 | **CDARP-TW Route Optimization** | Python, Google OR-Tools CP | [`projects/python-route-optimization`](projects/python-route-optimization/README.md) | [Python Script](projects/python-route-optimization/cdarp_tw_route_optimization.py) |

---

## Curriculum Vitae & Certifications

- **CV (Español):** [`cv/CV Español.pdf`](cv/CV%20Espa%C3%B1ol.pdf)
- **CV (English):** [`cv/CV English.pdf`](cv/CV%20English.pdf)
- **Verified Certifications (`certificates/`, 63 credentials across 7 tracks):**
  - [`analytics-productivity/`](certificates/analytics-productivity/) (9) — Google Data Analytics (240h), Excel, EDA, Financial Risk Analytics, BILIB BI/Office
  - [`business-intelligence/`](certificates/business-intelligence/) (5) — Power BI (DAX, Modeling, Visualization), BILIB BI & Big Data (120h)
  - [`databases-sql/`](certificates/databases-sql/) (3) — Advanced SQL, SQL for Data Science, Analytics with SQL & Python
  - [`python-ml-ai/`](certificates/python-ml-ai/) (15) — Python, ML, Neural Networks, NLP, AI/IoT, Linear & Dynamic Programming
  - [`statistics-r/`](certificates/statistics-r/) (10) — R for Data Science, Clustering, ANOVA, PCA, Time Series, Mathematics & Probability
  - [`cloud-cybersecurity/`](certificates/cloud-cybersecurity/) (5) — Cloud Foundations, Microsoft Azure, Cybersecurity & Governance
  - [`complementary/`](certificates/complementary/) (16) — Google Project Management (240h), Google UX Design (240h), Digital Marketing, Web Foundations

---

## Local Preview

Open `index.html` directly in a browser, or start a local static server from the repository root:

```bash
python -m http.server 8000
```

Then visit `http://localhost:8000/`.
