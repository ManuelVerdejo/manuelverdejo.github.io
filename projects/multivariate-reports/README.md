# Multivariate Statistical Analysis Reports (SPSS & R)

Collection of applied multivariate statistics technical reports produced in **SPSS** and **R**, covering Principal Component Analysis (PCA/ACP), cluster segmentation, and multiple linear regression on soil chemistry, botanical, and environmental datasets.

## Reports Included

### 1. [`ACP_Teno.pdf`](ACP_Teno.pdf) — Principal Component Analysis (SPSS · Proyecto Teno)
- **Dataset:** 39 soil grazing plots in the Teno Peninsula across **10 quantitative soil chemistry variables** (`pH`, `C.E.`, `Sat`, `P`, `MO`, `Ca`, `Na`, `Mg`, `K`, `C.I.C.`), excluding plot identifier and granulometric variables.
- **Methodology & Findings:** Standardization (Z-scores), Kolmogorov-Smirnov normality testing, KMO (`0.279`) & Bartlett sphericity (`p < 0.001`), component retention via cumulative variance (7 PCs for ~95%), scree plot, and Kaiser criterion (4 PCs > 1 explaining 78.2%), plus Varimax, Quartimax, and Equamax rotations (`Mg`, `Ca`, `C.I.C.` on PC1; `pH`, `MO` on PC2).

### 2. [`Cluster_Teno.pdf`](Cluster_Teno.pdf) — Cluster & ANOVA Analysis (SPSS · Iris Dataset under Teno Cover)
> **Dataset Transparency Note:** Although the report cover retains the *Proyecto Teno* template title, the analytical body evaluates the classic 150-sample **Iris** morphological dataset (`SEPALLEN`, `SEPALWID`, `PETALLEN`, `PETALWID`, and true species labels reserved exclusively for post-hoc validation).
- **Methodology & Findings:** Z-score standardization, Euclidean & Mahalanobis proximity matrices, hierarchical agglomerative & Ward dendrograms, forced `k = 3` K-Means convergence in 5 iterations (`50 / 38 / 62` cluster sizes), misclassification comparison against visual botanical classification, and one-way ANOVA confirming petal length (`PETALLEN`, `F = 1233.69`, `p < 0.001`) and petal width (`PETALWID`, `F = 646.18`, `p < 0.001`) as primary discriminators.

### 3. [`Regresion_Lineal_Rios_Nueva_York.pdf`](Regresion_Lineal_Rios_Nueva_York.pdf) — Multiple Linear Regression (SPSS · New York Rivers)
- **Dataset:** Environmental water-quality study across **20 New York rivers** (Ali S. Hadi) modeling nitrogen concentration (`CONCENTR`) from 4 surrounding land-use percentages (`AGRICOLA`, `FORESTAL`, `COMIND`, `RESIDENCIAL`).
- **Methodology & Findings:** Full OLS model (`R² = 0.709`, ANOVA `p < 0.001`) reveals severe multicollinearity (VIF up to `16.73`); Forward Selection retains `FORESTAL` and `COMIND` (`Adjusted R² = 0.657`, Tolerance `0.905`). Residual diagnostics cover Kolmogorov-Smirnov normality (`p = 0.200`), homoscedasticity scatter inspection, Durbin-Watson independence (`1.507`), and Cook's distance flagging influential rivers 4 and 5.

### 4. [`Cluster_Rios_Nueva_York.pdf`](Cluster_Rios_Nueva_York.pdf) — Cluster Analysis (SPSS & R · New York Rivers)
- **Dataset:** Same 20 New York rivers environmental matrix (Ali S. Hadi) standardized across all 5 quantitative variables.
- **Methodology & Findings:** Slide-format technical report combining SPSS hierarchical dendrograms (5 linkages: Ward, Average Within/Between, Complete, Single) and K-Means with R `factoextra` Elbow & Silhouette plots (`k = 2` optimal) plus 2D/3D PCA projections. Isolates highly urbanized **River 5** (industrial/residential extreme) from the remaining 19 rivers, validated via ANOVA (`RESIDENCIAL` `F = 479.50`, `COMIND` `F = 33.98`, `p < 0.001`).
