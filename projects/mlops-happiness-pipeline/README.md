# Global Happiness & Multimodal Satisfaction MLOps Pipeline (R)

End-to-end reproducible MLOps platform in **R** built with **`targets`**, **`tidymodels`**, **`modeltime`**, **`DALEX`**, **`MLflow`**, **`Shiny`**, and **`Plumber`**—covering automated data validation (`pointblank`), feature engineering, ensemble benchmarking (`glmnet`, `ranger`, `xgboost`), model explainability, REST API serving, and monitoring.

## Visual Results

| Model Comparison | Variable Importance |
| :---: | :---: |
| ![Model Comparison](plots/model_comparison.png) | ![Variable Importance](plots/variable_importance.png) |

## Architecture & Files
- [`_targets.R`](_targets.R) & [`run.R`](run.R) — Reproducible DAG orchestration pipeline.
- [`mlops.R`](mlops.R) & [`renv.lock`](renv.lock) — Environment setup and locked R package dependencies.
- [`R/`](R/) — Modular pipeline functions (`data_validation.R`, `functions.R`, `mlflow_integration.R`, `monitoring.R`).
- [`app.R`](app.R) — Interactive Shiny dashboard (`bslib`).
- [`api.R`](api.R) & [`deploy.R`](deploy.R) — Plumber REST API and deployment script.
- [`reports/validation_report.html`](reports/validation_report.html) & [`reports/technical_report.qmd`](reports/technical_report.qmd) — Automated validation & Quarto technical reporting.
- [`tests/testthat/test-pipeline.R`](tests/testthat/test-pipeline.R) — Automated `testthat` suite.
- `data/raw/` — Sample `.rds` datasets (`airline_satisfaction.rds`, `reviews.rds`, `survey_eurobarometer.rds`).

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
