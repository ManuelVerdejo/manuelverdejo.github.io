import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from Manifold_Cluster_Densidad import AdvancedUnsupervisedAnalysis


def test_hungarian_confusion_matrix_and_tsne_fallback(tmp_path):
    analyzer = AdvancedUnsupervisedAnalysis(n_clusters=3, random_state=42)
    X, y = analyzer.generate_synthetic_data(n_samples=120, dataset_type="blobs")
    assert X.shape[0] > 120

    # TSNE uses max_iter (scikit-learn >= 1.5 compatible)
    analyzer.perform_manifold_learning(methods=["pca", "tsne"])
    assert analyzer.embeddings["pca"].shape[1] == 2
    assert analyzer.embeddings["tsne"].shape[1] == 2

    analyzer.perform_clustering(embedding_method="pca", algorithms=["kmeans", "spectral", "gmm"])
    cm, acc = analyzer.create_confusion_matrix(algorithm="kmeans", show=False)
    assert cm is not None
    assert acc >= 0.85

    out_report = tmp_path / "report.txt"
    text = analyzer.generate_full_report(output_path=str(out_report))
    assert "Clusters verdaderos: 3" in text
    assert out_report.exists()


def test_unlabeled_stability_and_varied_dataset():
    analyzer = AdvancedUnsupervisedAnalysis(n_clusters=5, random_state=42)
    X_var, y_var = analyzer.generate_synthetic_data(n_samples=150, dataset_type="varied")
    assert len(np.unique(y_var[y_var != -1])) == 6

    # Unlabeled mode (labels_true = None) must not crash report or stability analysis
    analyzer.labels_true = None
    analyzer.perform_manifold_learning(methods=["pca"])
    analyzer.perform_clustering(embedding_method="pca", algorithms=["kmeans"])
    stab = analyzer.analyze_stability(n_iterations=2, noise_levels=[0.0, 0.1], show=False)
    assert "kmeans" in stab and len(stab["kmeans"][0.0]) >= 1
    rep = analyzer.generate_full_report(output_path=None)
    assert "N/A" in rep
