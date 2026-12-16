# Comprehensive BMW Global Sales Analysis (2010–2024)

End-to-end statistical and Machine Learning analysis of BMW sales data (2010–2024), combining outlier detection, temporal & geographic analysis, customer segmentation, depreciation modeling, **PCA**, **Clustering**, and **ML price & sales forecasting**, exported to a rich HTML/TXT executive report and 14 analytical charts.

## Visual Highlights

| Market Segmentation | ML Price Prediction |
| :---: | :---: |
| ![Market Segmentation](figures/10_market_segmentation.png) | ![ML Price Prediction](figures/12_ml_price_prediction.png) |

| Depreciation Analysis | PCA Analysis |
| :---: | :---: |
| ![Depreciation Analysis](figures/11_depreciation_analysis.png) | ![PCA Analysis](figures/14_pca_analysis.png) |

## Files
- [`bmw_sales_analysis.py`](bmw_sales_analysis.py) — Complete EDA, statistical, clustering, PCA, and ML pipeline.
- [`Dataset.csv`](Dataset.csv) & [`data_cleaned/BMW_cleaned.csv`](data_cleaned/BMW_cleaned.csv) — Raw and cleaned datasets.
- [`reports/BMW_Sales_Report.html`](reports/BMW_Sales_Report.html) & [`reports/BMW_Sales_Report.txt`](reports/BMW_Sales_Report.txt) — Executive reports.
- [`bmw_manual_pdf.html`](bmw_manual_pdf.html) — Technical manual.
- `figures/` — 14 high-resolution analytical visualizations.

## Quick Start
```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy
python bmw_sales_analysis.py
```
