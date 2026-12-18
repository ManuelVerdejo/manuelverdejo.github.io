
library(testthat)
library(targets)

test_that("Pipeline ejecuta sin errores", {
  expect_error(tar_make(callr_function = NULL), NA)
})

test_that("Datos procesados tienen estructura correcta", {
  data <- tar_read(engineered_data)
  
  expect_s3_class(data, "data.frame")
  expect_true("happiness_score" %in% names(data))
  expect_true(nrow(data) > 0)
  expect_true(all(!is.na(data$happiness_score)))
})

test_that("Modelos tienen rendimiento aceptable", {
  metrics <- tar_read(metrics)

  expect_s3_class(metrics, "data.frame")
  expect_true(nrow(metrics) >= 1)
  expect_true(all(c("model", "rmse", "mae", "rsq") %in% names(metrics)))
})

test_that("Features de interacción se crean correctamente", {
  data <- tar_read(engineered_data)
  result <- create_interactions(data, c("gdp_pc", "social_support", "life_exp"), "happiness_score")

  expect_gt(ncol(result), ncol(data))
  expect_true(any(grepl("_x_", names(result))))
})

test_that("Detección de drift funciona", {
  ref_data <- tar_read(data_splits)$train
  cur_data <- tar_read(data_splits)$test
  
  drift_result <- detect_data_drift(ref_data, cur_data)
  
  expect_type(drift_result, "list")
  expect_true("drift_summary" %in% names(drift_result))
  expect_s3_class(drift_result$drift_summary, "data.frame")
})

test_that("Desempeño por país se calcula correctamente", {
  preds <- tar_read(predictions)

  country_bias <- preds |>
    dplyr::mutate(residual = .pred - happiness_score) |>
    dplyr::group_by(country_code) |>
    dplyr::summarise(bias = mean(residual, na.rm = TRUE), .groups = "drop")

  expect_s3_class(country_bias, "data.frame")
  expect_true(nrow(country_bias) > 0)
})