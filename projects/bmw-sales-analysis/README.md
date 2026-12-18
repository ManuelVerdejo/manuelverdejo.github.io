# Comprehensive BMW Global Sales Analysis (2010–2024)

End-to-end statistical and Machine Learning analysis of BMW sales data (2010–2024), combining outlier detection, temporal & geographic analysis, customer segmentation, depreciation modeling, **PCA**, **Clustering**, point price elasticity, and **leak-free `ColumnTransformer` + `Pipeline` price & sales modeling**, exported to escaped HTML/TXT executive reports and 14 analytical charts.

> **Dataset Transparency Note:** `Dataset.csv` (50,000 rows) is a synthetic benchmark dataset generated with approximately uniform independent distributions across regions, fuels, and prices. As a result, predictive models correctly report $R^2 \approx 0$ (no spurious signal or leakage).

## Visual Highlights

| Market Segmentation | ML Price Prediction |
| :---: | :---: |
| ![Market Segmentation](figures/10_market_segmentation.png) | ![ML Price Prediction](figures/12_ml_price_prediction.png) |

| Depreciation Analysis | PCA Analysis |
| :---: | :---: |
| ![Depreciation Analysis](figures/11_depreciation_analysis.png) | ![PCA Analysis](figures/14_pca_analysis.png) |

## Files
- [`bmw_sales_analysis.py`](bmw_sales_analysis.py) — Modular EDA, elasticity, clustering, PCA, `OneHotEncoder` ML pipelines, and CLI runner.
- [`Dataset.csv`](Dataset.csv) & [`data_cleaned/BMW_cleaned.csv`](data_cleaned/BMW_cleaned.csv) — Raw and cleaned datasets.
- [`reports/BMW_Sales_Report.html`](reports/BMW_Sales_Report.html) & [`reports/BMW_Sales_Report.txt`](reports/BMW_Sales_Report.txt) — Executive reports.
- [`tests/test_bmw_analysis.py`](tests/test_bmw_analysis.py) — Fast `pytest` suite using synthetic fixtures in `tmp_path`.
- [`bmw_manual_pdf.html`](bmw_manual_pdf.html) — Technical manual.
- `figures/` — 14 high-resolution analytical visualizations.

## Quick Start
```bash
pip install -r requirements.txt
python bmw_sales_analysis.py --fast --output-dir .
pytest tests/ -v
```
