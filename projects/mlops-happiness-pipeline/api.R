library(plumber)
library(targets)
library(tidymodels)

#* @apiTitle Global Happiness Prediction API
#* @apiDescription API para servir predicciones del modelo de felicidad global
#* @apiVersion 1.0.0

# Cargar modelo al iniciar (fitted_xgboost existe en _targets.R)
model_loaded <- tar_read(fitted_xgboost)

complete_model_inputs <- function(df) {
  defaults <- list(
    country_code = "UNK",
    year = 2024L,
    gdp_pc = NA_real_,
    social_support = NA_real_,
    freedom = NA_real_,
    corruption = NA_real_,
    life_exp = NA_real_,
    gini = NA_real_,
    unemployment = NA_real_,
    co2_pc = NA_real_,
    temp_anomaly = NA_real_,
    gdelt_tone = NA_real_,
    happiness_lag1 = NA_real_,
    gdp_growth = NA_real_,
    socio_climate_vuln = NA_real_,
    affect_positive = NA_real_
  )
  for (nm in names(defaults)) {
    if (!nm %in% names(df)) {
      df[[nm]] <- defaults[[nm]]
    }
  }
  if (all(is.na(df$socio_climate_vuln)) && !all(is.na(df$temp_anomaly)) && !all(is.na(df$corruption))) {
    df$socio_climate_vuln <- df$temp_anomaly * df$corruption
  }
  df
}

#* Healthcheck endpoint
#* @get /health
function() {
  list(
    status = "healthy",
    timestamp = Sys.time(),
    version = "1.0.0"
  )
}

#* Obtener predicción de felicidad
#* @param gdp_pc:numeric PIB per cápita
#* @param social_support:numeric Soporte social (0-1)
#* @param freedom:numeric Libertad (0-1)
#* @param corruption:numeric Percepción de corrupción (0-1)
#* @param life_exp:numeric Expectativa de vida
#* @post /predict
function(gdp_pc, social_support, freedom, corruption, life_exp) {
  
  # Validación de inputs
  if (any(is.na(c(gdp_pc, social_support, freedom, corruption, life_exp)))) {
    return(list(
      error = "Todos los parámetros son requeridos",
      status = 400
    ))
  }
  
  # Crear data frame de entrada
  input_data <- tibble(
    gdp_pc = as.numeric(gdp_pc),
    social_support = as.numeric(social_support),
    freedom = as.numeric(freedom),
    corruption = as.numeric(corruption),
    life_exp = as.numeric(life_exp)
  )
  
  # Completar columnas opcionales con NAs para recipe_base
  input_data <- complete_model_inputs(input_data)

  # Realizar predicción
  prediction <- predict(model_loaded, input_data)
  
  list(
    happiness_score = round(prediction$.pred[1], 3),
    confidence_interval_95 = c(
      round(prediction$.pred[1] - 1.96 * 0.35, 3),
      round(prediction$.pred[1] + 1.96 * 0.35, 3)
    ),
    timestamp = Sys.time(),
    model_version = "v1.0.0"
  )
}

#* Predicción batch (múltiples países)
#* @param data:object JSON array con múltiples observaciones
#* @post /predict_batch
function(data) {
  
  # Parsear JSON
  input_df <- jsonlite::fromJSON(data)
  
  # Validar estructura
  required_cols <- c("gdp_pc", "social_support", "freedom", "corruption", "life_exp")
  if (!all(required_cols %in% names(input_df))) {
    return(list(
      error = paste("Columnas requeridas:", paste(required_cols, collapse = ", ")),
      status = 400
    ))
  }
  
  # Completar columnas opcionales y predecir
  input_df <- complete_model_inputs(as_tibble(input_df))
  predictions <- predict(model_loaded, input_df)
  
  input_df %>%
    mutate(
      happiness_prediction = round(predictions$.pred, 3),
      timestamp = Sys.time()
    )
}

#* Obtener importancia de features
#* @get /feature_importance
function() {
  tar_read(var_importance) %>%
    as_tibble() %>%
    arrange(desc(dropout_loss)) %>%
    head(10)
}

#* Verificar fairness del modelo por país
#* @get /fairness_report
function() {
  tar_read(predictions) %>%
    mutate(residual = .pred - happiness_score) %>%
    group_by(country_code) %>%
    summarise(
      n = n(),
      mean_bias = mean(residual, na.rm = TRUE),
      rmse = sqrt(mean(residual^2, na.rm = TRUE)),
      .groups = "drop"
    )
}

#* Obtener métricas del modelo
#* @get /metrics
function() {
  tar_read(metrics) %>%
    select(model, rmse, mae, rsq)
}

# Para ejecutar:
# pr <- plumber::plumb("api.R")
# pr$run(host = "0.0.0.0", port = 8000)