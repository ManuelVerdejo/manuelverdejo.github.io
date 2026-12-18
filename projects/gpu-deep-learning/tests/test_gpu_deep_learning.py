import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import DeepLearning_GPU as dl_gpu


def test_eigengap_heuristic_k3():
    # Three exact connected components -> eigenvalues ~ [0, 0, 0, ..., 1, 1, ...]
    block = np.ones((6, 6), dtype=float)
    affinity = np.block([
        [block, np.zeros((6, 6)), np.zeros((6, 6))],
        [np.zeros((6, 6)), block, np.zeros((6, 6))],
        [np.zeros((6, 6)), np.zeros((6, 6)), block],
    ])
    clusterer = dl_gpu.AdvancedClustering(dl_gpu.SystemConfig(use_gpu=False))
    k = clusterer.eigengap_heuristic(affinity, max_k=10)
    assert k == 3


def test_kmeans_spectral_outlier_filter_and_compare():
    rng = np.random.default_rng(42)
    c1 = rng.normal(0.0, 0.25, size=(20, 4))
    c2 = rng.normal(5.0, 0.25, size=(20, 4))
    c3 = rng.normal(-5.0, 0.25, size=(20, 4))
    X = np.vstack([c1, c2, c3])

    cfg = dl_gpu.SystemConfig(use_gpu=False, batch_size=16, random_state=42)
    extractor = dl_gpu.ImageFeatureExtractor(use_pca=True, n_components=100)
    feats = extractor.extract(X.reshape(-1, 2, 2))
    assert feats.shape == (60, 4)

    clusterer = dl_gpu.AdvancedClustering(cfg)
    km = clusterer.minibatch_kmeans(feats, k_range=(2, 5))
    assert "k_scores" not in km.metrics
    assert km.n_clusters == 3

    sp = clusterer.spectral_clustering(feats, n_clusters=3, use_eigengap=False)
    df = dl_gpu.ClusteringEvaluator.compare_algorithms([km, sp])
    assert list(df["Algorithm"])[0] in {"MiniBatchKMeans", "SpectralClustering"}

    filt = dl_gpu.OutlierFilter(cfg)
    scores = np.array([0.1] * 59 + [np.nan])
    clean, mask = filt.filter_outliers(X, scores)
    assert mask.shape == (60,)
    assert len(clean) >= 1

    robust = dl_gpu.ClusteringEvaluator.robustness_analysis(
        feats, lambda d: clusterer.minibatch_kmeans(d, k_range=(2, 4)), noise_levels=[0.0, 0.1], n_trials=2
    )
    assert "noise_0.0" in robust and np.isfinite(robust["noise_0.1"]["mean"])


def test_contrastive_autoencoder_if_torch_available():
    if not dl_gpu.TORCH_AVAILABLE:
        pytest.skip("PyTorch not installed")
    rng = np.random.default_rng(7)
    X = rng.normal(size=(33, 8)).astype(np.float32)  # 33 % 16 == 1 triggers BatchNorm tail-batch guard
    cfg = dl_gpu.SystemConfig(
        use_gpu=False,
        autoencoder_latent_dim=4,
        autoencoder_epochs=3,
        batch_size=16,
        random_state=7,
    )
    learner = dl_gpu.DeepEmbeddingLearner(cfg)
    embeddings = learner.train_autoencoder(X, use_contrastive=True)
    assert embeddings.shape == (33, 4)
