# Statistical Modeling in R (LOESS, Bootstrap, Clustering & PCA)

Applied statistical modeling and multivariate inference scripts in **R** implementing **OLS & stepwise regression diagnostics** (ANOVA, aligned VIF/Tolerance, Shapiro-Wilk, Breusch-Pagan, Cook's distance), **non-parametric LOESS smoothing**, **Bootstrap resampling** (`boot`), **PCA & factor rotations** (`FactoMineR`, `GPArotation`), **5-linkage hierarchical dendrograms**, **K-Medoids (`pam`) / K-Means clustering** (Silhouette, Calinski-Harabasz, Elbow), and interactive **3D Plotly** charts.

> **Reproducible Fallback:** Both scripts automatically generate a deterministic seeded synthetic multivariate cohort (`set.seed(42)`, 100 observations, 6 correlated variables) when user datasets (`datos_cliente` / `datosEjemplo`) are not preloaded in the R session, and validate required packages cleanly without triggering runtime `install.packages()`.

## Scripts Included
- [`modelado_loess_clustering_pca.R`](modelado_loess_clustering_pca.R) — Linear regression diagnostics, multivariate LOESS, Mardia MVN & KMO/Bartlett checks, Bootstrap PCA stability, 5-linkage hierarchical clustering, K-Medoids (PAM), K-Means optimization, and 3D Plotly visualizations.
- [`regresion_loess_bootstrap_pca.R`](regresion_loess_bootstrap_pca.R) — Stepwise AIC regression, Bootstrap coefficient confidence intervals, linear vs. LOESS comparisons (`ggplot2`), Varimax/Quartimax/Equamax factor rotations (`GPArotation`), hierarchical linkage comparison, and optimal K-Medoids/K-Means selection.

## Required CRAN Packages
`MVN`, `psych`, `FactoMineR`, `GPArotation`, `boot`, `factoextra`, `ggplot2`, `tidyr`, `viridis`, `cluster`, `plotly`, `car`, `moments`, `lmtest`, `MASS`, `NbClust`, `ggdendro`, `patchwork`, `dendextend`, `RColorBrewer`, `fpc`.

## Usage
```r
# Optionally preload your own data frame (datos_cliente or datosEjemplo), or rely on the seeded synthetic fallback:
source("modelado_loess_clustering_pca.R")
source("regresion_loess_bootstrap_pca.R")
```
