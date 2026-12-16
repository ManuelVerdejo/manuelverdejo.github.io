# Manifold Learning & Density Clustering Pipeline

Unsupervised machine learning pipeline combining manifold dimensionality reduction (**UMAP**, **PCA**) with density and spectral clustering (**HDBSCAN**, **Spectral Clustering**, **GMM**, **K-Means**), internal/external cluster validation (Silhouette, Davies-Bouldin, Calinski-Harabasz, ARI, NMI), and interactive 3D visualizations in **Plotly**.

## Files
- [`Manifold_Cluster_Densidad.py`](Manifold_Cluster_Densidad.py) — Full clustering, density estimation, validation, and 3D plotting suite.
- [`Manual.pdf`](Manual.pdf) — Technical documentation.

## Quick Start
```bash
pip install numpy pandas matplotlib seaborn scikit-learn umap-learn hdbscan plotly scipy
python Manifold_Cluster_Densidad.py
```
