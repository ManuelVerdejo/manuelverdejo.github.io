# Global Happiness & Multimodal Satisfaction MLOps Pipeline (R)

End-to-end reproducible MLOps platform in **R** built with **`targets`**, **`tidymodels`** (`glmnet`, `ranger`, `xgboost`), **`pointblank`**, **`DALEX`**, **`MLflow`**, **`Shiny`**, **`Plumber`**, and **`testthat`**—covering automated data validation, lag/interaction feature engineering, model benchmarking, explainability, KS-test drift monitoring, and REST API serving.

> **Data Transparency Note:** The main `targets` DAG (`raw_data`) generates a reproducible synthetic 10-country panel (`USA`, `DEU`, `JPN`, `BRA`, `IND`, `ZAF`, `CHN`, `GBR`, `FRA`, `CAN`) over 2010–2023, while `data/raw/` stores auxiliary `.rds` sample datasets.

## Visual Results

| Model Comparison | Variable Importance |
| :---: | :---: |
| ![Model Comparison](plots/model_comparison.png) | ![Variable Importance](plots/variable_importance.png) |

## Architecture & Files
- [`_targets.R`](_targets.R) & [`run.R`](run.R) — Reproducible DAG orchestration pipeline.
- [`mlops.R`](mlops.R) & [`renv.lock`](renv.lock) — Environment setup and locked R package dependencies.
- [`R/`](R/) — Modular pipeline functions (`data_validation.R`, `functions.R`, `mlflow_integration.R`, `monitoring.R`).
- [`app.R`](app.R) — Interactive Shiny dashboard (`bslib`).
- [`api.R`](api.R) & [`deploy.R`](deploy.R) — Plumber REST API and deployment script aligned with `_targets.R` targets.
- [`reports/validation_report.html`](reports/validation_report.html) & [`reports/technical_report.qmd`](reports/technical_report.qmd) — Automated validation & Quarto technical reporting.
- [`tests/testthat/test-pipeline.R`](tests/testthat/test-pipeline.R) — Automated `testthat` suite.
- `data/raw/` — Auxiliary `.rds` sample datasets (`airline_satisfaction.rds`, `reviews.rds`, `survey_eurobarometer.rds`).

## Quick Start
```r
# Restore dependencies
renv::restore()

# Execute pipeline
targets::tar_make()

# Launch Shiny dashboard or Plumber API
shiny::runApp("app.R")
plumber::plumb("api.R")$run(port = 8000)
```
