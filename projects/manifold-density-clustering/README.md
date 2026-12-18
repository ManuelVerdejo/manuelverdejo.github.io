# Manifold Learning & Density Clustering Pipeline

Unsupervised machine learning pipeline combining manifold dimensionality reduction (**UMAP**, **t-SNE**, **PCA**) with density and spectral clustering (**HDBSCAN**, **Spectral Clustering**, **DBSCAN**, **GMM**, **K-Means**), internal/external cluster validation (Silhouette, Davies-Bouldin, Calinski-Harabasz, ARI, NMI), Hungarian-aligned confusion matrices, stability resampling, and interactive 3D visualizations in **Plotly**.

## Files
- [`Manifold_Cluster_Densidad.py`](Manifold_Cluster_Densidad.py) — Full clustering, KDE density estimation, Hungarian-aligned validation, stability analysis, and 3D plotting suite.
- [`tests/test_manifold_clustering.py`](tests/test_manifold_clustering.py) — Automated `pytest` suite covering unsupervised benchmarks and label-aligned confusion matrices.
- [`Manual.pdf`](Manual.pdf) — Technical documentation.

## Quick Start
```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy umap-learn hdbscan plotly pytest
python Manifold_Cluster_Densidad.py --no-plots
pytest tests/ -v
```
