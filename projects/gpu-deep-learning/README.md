# GPU-Accelerated Unsupervised Deep Learning Platform

Modular unsupervised Deep Learning framework with optional **PyTorch** GPU acceleration—combining a 2-view **NT-Xent contrastive Autoencoder**, **UMAP / t-SNE / PCA** manifold projection, **HDBSCAN / Spectral / GMM / K-Means** clustering (with eigengap heuristic), and **Isolation Forest / LOF / Autoencoder** anomaly detection (`--no-dl` CPU fallback included).

## Files
- [`DeepLearning_GPU.py`](DeepLearning_GPU.py) — Modular architecture, preprocessing pipelines, contrastive trainer, and clustering/anomaly engines.
- [`tests/test_gpu_deep_learning.py`](tests/test_gpu_deep_learning.py) — Automated `pytest` suite covering preprocessing, spectral eigengap heuristics, and classical/DL pipelines.
- [`Manual.pdf`](Manual.pdf) — Technical documentation.

## Quick Start
```bash
pip install -r requirements.txt
python DeepLearning_GPU.py
python DeepLearning_GPU.py --no-dl --no-plots
pytest tests/ -v
```
