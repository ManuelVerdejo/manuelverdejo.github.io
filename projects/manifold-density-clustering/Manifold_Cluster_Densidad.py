from __future__ import annotations

"""
Sistema Avanzado de Análisis No Supervisado
===========================================
Implementación completa de Manifold Learning, Clustering Comparativo y Validación por Densidad

Requisitos:
pip install numpy pandas matplotlib seaborn scikit-learn umap-learn hdbscan plotly scipy
"""

import argparse
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    matplotlib = None
    plt = None
    MATPLOTLIB_AVAILABLE = False

try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    sns = None
    SEABORN_AVAILABLE = False

from sklearn.datasets import make_blobs, make_moons, make_circles
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, SpectralClustering, MiniBatchKMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (silhouette_score, davies_bouldin_score, 
                             calinski_harabasz_score, adjusted_rand_score, 
                             normalized_mutual_info_score, confusion_matrix)
from sklearn.neighbors import KernelDensity
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import warnings

# Importaciones avanzadas
try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    umap = None
    UMAP_AVAILABLE = False

try:
    import hdbscan
    HDBSCAN_AVAILABLE = True
except ImportError:
    hdbscan = None
    HDBSCAN_AVAILABLE = False

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    go = px = make_subplots = None
    PLOTLY_AVAILABLE = False

if MATPLOTLIB_AVAILABLE:
    try:
        plt.style.use('seaborn-v0_8-darkgrid')
    except OSError:
        pass
if SEABORN_AVAILABLE:
    sns.set_palette("husl")

class AdvancedUnsupervisedAnalysis:
    """
    Sistema completo de análisis no supervisado con:
    - Manifold Learning (UMAP, t-SNE, PCA)
    - Clustering Comparativo (K-means, Spectral, HDBSCAN, GMM)
    - Validación por Densidad (KDE, GLOSH)
    - Optimización de hiperparámetros
    """
    
    def __init__(self, n_clusters=5, random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.data = None
        self.labels_true = None
        self.embeddings = {}
        self.clustering_results = {}
        self.metrics = {}
        
    def generate_synthetic_data(self, n_samples=1000, dataset_type='blobs', noise=0.05):
        """
        Genera datos sintéticos para análisis
        
        Parámetros:
        -----------
        n_samples : int
            Número de muestras
        dataset_type : str
            'blobs', 'moons', 'circles', 'varied'
        noise : float
            Nivel de ruido
        """
        print(f"\n{'='*60}")
        print(f"Generando dataset: {dataset_type}")
        print(f"{'='*60}")
        
        rng = np.random.default_rng(self.random_state)
        if dataset_type == 'blobs':
            X, y = make_blobs(n_samples=n_samples, n_features=10, 
                             centers=self.n_clusters, cluster_std=1.5,
                             random_state=self.random_state)
        elif dataset_type == 'moons':
            X, y = make_moons(n_samples=n_samples, noise=noise, 
                             random_state=self.random_state)
            # Añadir dimensiones de ruido adicionales reproducibles
            X = np.hstack([X, rng.standard_normal((n_samples, 8))])
        elif dataset_type == 'circles':
            X, y = make_circles(n_samples=n_samples, noise=noise, factor=0.5,
                               random_state=self.random_state)
            X = np.hstack([X, rng.standard_normal((n_samples, 8))])
        elif dataset_type == 'varied':
            # Clusters con diferentes densidades y formas (2 + 2 + 2 = 6 clusters)
            n_part = n_samples // 3
            X1, y1 = make_blobs(n_samples=n_part, n_features=10, 
                               centers=2, cluster_std=[1.0, 2.5],
                               random_state=self.random_state)
            X2, y2 = make_blobs(n_samples=n_part, n_features=10, 
                               centers=2, cluster_std=0.5,
                               random_state=self.random_state + 1)
            X2 += 10
            X3, y3 = make_moons(n_samples=n_part, noise=0.1,
                                random_state=self.random_state)
            X3 = np.hstack([X3 + 5, rng.standard_normal((n_part, 8))])
            
            X = np.vstack([X1, X2, X3])
            y = np.hstack([y1, y2 + 2, y3 + 4])
            self.n_clusters = len(np.unique(y))
        else:
            raise ValueError(f"dataset_type desconocido: {dataset_type}")
        
        # Normalizar
        X = StandardScaler().fit_transform(X)
        
        # Añadir outliers reproducibles
        n_outliers = int(len(X) * 0.03)
        if n_outliers > 0:
            outliers = rng.uniform(-4, 4, size=(n_outliers, X.shape[1]))
            X = np.vstack([X, outliers])
            y = np.hstack([y, np.full(n_outliers, -1)])
        
        self.data = X
        self.labels_true = y
        
        print(f"✓ Datos generados: {X.shape[0]} muestras, {X.shape[1]} características")
        print(f"✓ Clusters verdaderos: {len(np.unique(y[y != -1]))}")
        print(f"✓ Outliers: {n_outliers}")
        
        return X, y
    
    def perform_manifold_learning(self, methods=None, umap_n_neighbors=30):
        """
        Aplica técnicas de reducción de dimensionalidad
        
        Parámetros:
        -----------
        methods : list
            Lista de métodos: 'pca', 'umap', 'tsne'
        """
        if methods is None:
            methods = ['pca', 'umap']
        print(f"\n{'='*60}")
        print("MANIFOLD LEARNING - Reducción de Dimensionalidad")
        print(f"{'='*60}")
        
        X = self.data
        
        for method in methods:
            print(f"\n→ Aplicando {method.upper()}...")
            
            if method == 'pca':
                reducer = PCA(n_components=2, random_state=self.random_state)
                embedding = reducer.fit_transform(X)
                explained_var = reducer.explained_variance_ratio_.sum()
                print(f"  Varianza explicada: {explained_var:.2%}")
                
            elif method == 'umap' and UMAP_AVAILABLE:
                nn = max(2, min(int(umap_n_neighbors), len(X) - 1))
                reducer = umap.UMAP(n_components=2, n_neighbors=nn, 
                                   min_dist=0.1, metric='euclidean',
                                   random_state=self.random_state)
                embedding = reducer.fit_transform(X)
                print(f"  Hiperparámetros: n_neighbors={nn}, min_dist=0.1")
                
            elif method == 'tsne':
                from sklearn.manifold import TSNE
                perplexity = min(30, max(5, len(X) // 4))
                reducer = TSNE(n_components=2, perplexity=perplexity, max_iter=1000,
                              random_state=self.random_state)
                embedding = reducer.fit_transform(X)
                print(f"  Hiperparámetros: perplexity={perplexity}, max_iter=1000")
            else:
                print(f"  ✗ Método {method} no disponible")
                continue
            
            self.embeddings[method] = embedding
            print(f"  ✓ Embedding generado: {embedding.shape}")
    
    def optimize_umap_parameters(self, n_neighbors_range=None, show=False):
        """
        Optimiza hiperparámetros de UMAP usando métricas de clustering
        """
        if not UMAP_AVAILABLE:
            print("✗ UMAP no disponible")
            return None, None
        if n_neighbors_range is None:
            n_neighbors_range = [5, 15, 30, 50, 100]
        
        print(f"\n{'='*60}")
        print("OPTIMIZACIÓN DE HIPERPARÁMETROS UMAP")
        print(f"{'='*60}")
        
        results = []
        X = self.data
        
        for n_neighbors in n_neighbors_range:
            print(f"\n→ Probando n_neighbors={n_neighbors}...")
            
            reducer = umap.UMAP(n_components=2, n_neighbors=n_neighbors,
                               min_dist=0.1, random_state=self.random_state)
            embedding = reducer.fit_transform(X)
            
            # Evaluar con K-means temporal
            kmeans = KMeans(n_clusters=self.n_clusters, random_state=self.random_state)
            labels = kmeans.fit_predict(embedding)
            
            sil = silhouette_score(embedding, labels)
            dbi = davies_bouldin_score(embedding, labels)
            chi = calinski_harabasz_score(embedding, labels)
            
            results.append({
                'n_neighbors': n_neighbors,
                'silhouette': sil,
                'dbi': dbi,
                'chi': chi
            })
            
            print(f"  Silhouette: {sil:.3f}, DBI: {dbi:.3f}, CHI: {chi:.1f}")
        
        # Visualizar resultados
        df_results = pd.DataFrame(results)
        
        if MATPLOTLIB_AVAILABLE:
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            
            axes[0].plot(df_results['n_neighbors'], df_results['silhouette'], 
                        marker='o', linewidth=2, markersize=8)
            axes[0].set_xlabel('n_neighbors', fontsize=12)
            axes[0].set_ylabel('Silhouette Score', fontsize=12)
            axes[0].set_title('Optimización: Silhouette Score', fontsize=13, fontweight='bold')
            axes[0].grid(True, alpha=0.3)
            
            axes[1].plot(df_results['n_neighbors'], df_results['dbi'], 
                        marker='s', linewidth=2, markersize=8, color='coral')
            axes[1].set_xlabel('n_neighbors', fontsize=12)
            axes[1].set_ylabel('Davies-Bouldin Index', fontsize=12)
            axes[1].set_title('Optimización: DBI (menor es mejor)', fontsize=13, fontweight='bold')
            axes[1].grid(True, alpha=0.3)
            
            axes[2].plot(df_results['n_neighbors'], df_results['chi'], 
                        marker='^', linewidth=2, markersize=8, color='green')
            axes[2].set_xlabel('n_neighbors', fontsize=12)
            axes[2].set_ylabel('Calinski-Harabasz Index', fontsize=12)
            axes[2].set_title('Optimización: CHI (mayor es mejor)', fontsize=13, fontweight='bold')
            axes[2].grid(True, alpha=0.3)
            
            plt.tight_layout()
            if show:
                plt.show()
            else:
                plt.close(fig)
        
        best_idx = df_results['silhouette'].idxmax()
        best_n_neighbors = int(df_results.loc[best_idx, 'n_neighbors'])
        print(f"\n✓ Mejor n_neighbors: {best_n_neighbors}")
        
        return df_results, best_n_neighbors
    
    def compute_eigengap(self, max_k=10, show=False):
        """
        Calcula la heurística Eigengap para Spectral Clustering
        """
        print(f"\n{'='*60}")
        print("HEURÍSTICA EIGENGAP - Selección de K Óptimo")
        print(f"{'='*60}")
        
        from sklearn.neighbors import kneighbors_graph
        from scipy.sparse.linalg import eigsh
        from scipy.sparse import csgraph
        
        X = self.embeddings.get('umap', self.embeddings.get('pca', self.data))
        k_nn = max(2, min(10, len(X) - 1))
        eff_max_k = max(3, min(max_k, len(X) - 2))
        
        connectivity = kneighbors_graph(X, n_neighbors=k_nn, include_self=False)
        affinity = 0.5 * (connectivity + connectivity.T)
        
        laplacian = csgraph.laplacian(affinity, normed=True)
        eigenvalues, _ = eigsh(laplacian, k=eff_max_k, which='SM')
        eigenvalues = np.sort(eigenvalues)
        gaps = np.diff(eigenvalues)
        
        # Ignorar gaps[0] (lambda_1 - lambda_0) para garantizar K >= 2
        if len(gaps) > 1:
            max_gap_idx = int(np.argmax(gaps[1:]) + 1)
        else:
            max_gap_idx = int(np.argmax(gaps))
        optimal_k = max_gap_idx + 1
        
        if MATPLOTLIB_AVAILABLE:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            
            k_range = np.arange(1, eff_max_k + 1)
            ax1.plot(k_range, eigenvalues, marker='o', linewidth=2, markersize=8)
            ax1.set_xlabel('K (número de clusters)', fontsize=12)
            ax1.set_ylabel('Eigenvalue λ_k', fontsize=12)
            ax1.set_title('Eigenvalues del Laplaciano', fontsize=13, fontweight='bold')
            ax1.grid(True, alpha=0.3)
            
            gap_k_range = np.arange(1, eff_max_k)
            ax2.bar(gap_k_range, gaps, alpha=0.7, color='coral', edgecolor='black')
            ax2.set_xlabel('K', fontsize=12)
            ax2.set_ylabel('Gap (λ_{k+1} - λ_k)', fontsize=12)
            ax2.set_title('Eigengap (seleccionar K con máximo gap)', fontsize=13, fontweight='bold')
            ax2.grid(True, alpha=0.3, axis='y')
            ax2.bar(optimal_k, gaps[max_gap_idx], color='red', alpha=0.9, 
                   label=f'K óptimo = {optimal_k}')
            ax2.legend()
            
            plt.tight_layout()
            if show:
                plt.show()
            else:
                plt.close(fig)
        
        print(f"\n✓ K óptimo según Eigengap: {optimal_k}")
        print(f"✓ Gap máximo: {gaps[max_gap_idx]:.4f}")
        
        return optimal_k, eigenvalues, gaps
    
    def perform_clustering(self, embedding_method='umap', 
                          algorithms=None):
        """
        Aplica diferentes algoritmos de clustering
        """
        if algorithms is None:
            algorithms = ['kmeans', 'spectral', 'hdbscan', 'gmm']
        print(f"\n{'='*60}")
        print("CLUSTERING COMPARATIVO")
        print(f"{'='*60}")
        
        X = self.embeddings.get(embedding_method, self.data)
        
        for algorithm in algorithms:
            print(f"\n→ {algorithm.upper()}...")
            
            if algorithm == 'kmeans':
                clusterer = MiniBatchKMeans(n_clusters=self.n_clusters, 
                                           init='k-means++',
                                           random_state=self.random_state,
                                           batch_size=256)
                labels = clusterer.fit_predict(X)
                
            elif algorithm == 'spectral':
                clusterer = SpectralClustering(n_clusters=self.n_clusters,
                                              affinity='rbf',
                                              random_state=self.random_state)
                labels = clusterer.fit_predict(X)
                
            elif algorithm == 'hdbscan' and HDBSCAN_AVAILABLE:
                clusterer = hdbscan.HDBSCAN(min_cluster_size=15,
                                           min_samples=5,
                                           gen_min_span_tree=True)
                labels = clusterer.fit_predict(X)
                
                # Obtener outlier scores (GLOSH)
                outlier_scores = clusterer.outlier_scores_
                self.clustering_results[f'{algorithm}_outlier_scores'] = outlier_scores
                
                n_clusters_found = len(np.unique(labels[labels != -1]))
                n_outliers = np.sum(labels == -1)
                print(f"  Clusters encontrados: {n_clusters_found}")
                print(f"  Outliers detectados: {n_outliers}")
                
            elif algorithm == 'gmm':
                clusterer = GaussianMixture(n_components=self.n_clusters,
                                           covariance_type='full',
                                           random_state=self.random_state)
                clusterer.fit(X)
                labels = clusterer.predict(X)
                probs = clusterer.predict_proba(X)
                self.clustering_results[f'{algorithm}_probs'] = probs
                
            else:
                print(f"  ✗ Algoritmo {algorithm} no disponible")
                continue
            
            self.clustering_results[algorithm] = labels
            
            # Calcular métricas
            self._compute_metrics(X, labels, algorithm)
    
    def _compute_metrics(self, X, labels, algorithm_name):
        """
        Calcula métricas de evaluación para clustering
        """
        # Filtrar outliers para métricas (si existen)
        mask = labels != -1
        X_filtered = X[mask]
        labels_filtered = labels[mask]
        
        if len(np.unique(labels_filtered)) < 2:
            print(f"  ✗ No hay suficientes clusters para evaluar")
            return
        
        # Métricas intrínsecas
        sil = silhouette_score(X_filtered, labels_filtered)
        dbi = davies_bouldin_score(X_filtered, labels_filtered)
        chi = calinski_harabasz_score(X_filtered, labels_filtered)
        
        metrics_dict = {
            'silhouette': sil,
            'davies_bouldin': dbi,
            'calinski_harabasz': chi
        }
        
        # Métricas extrínsecas (si hay labels verdaderas)
        if self.labels_true is not None:
            labels_true_filtered = self.labels_true[mask]
            
            # Solo calcular si no todos son outliers
            if len(np.unique(labels_true_filtered[labels_true_filtered != -1])) > 1:
                ari = adjusted_rand_score(labels_true_filtered, labels_filtered)
                nmi = normalized_mutual_info_score(labels_true_filtered, labels_filtered)
                
                metrics_dict['ari'] = ari
                metrics_dict['nmi'] = nmi
                
                print(f"  ARI: {ari:.3f}, NMI: {nmi:.3f}")
        
        self.metrics[algorithm_name] = metrics_dict
        
        print(f"  Silhouette: {sil:.3f}, DBI: {dbi:.3f}, CHI: {chi:.1f}")
    
    def visualize_manifold(self, embedding_method='umap', show_all_algorithms=True, show=False):
        """
        Visualiza proyecciones del manifold con resultados de clustering
        """
        if not MATPLOTLIB_AVAILABLE:
            print("✗ Matplotlib no disponible")
            return
        if embedding_method not in self.embeddings:
            print(f"✗ Embedding {embedding_method} no disponible")
            return
        
        X_2d = self.embeddings[embedding_method]
        alg_keys = [k for k in self.clustering_results if '_outlier_scores' not in k and '_probs' not in k]
        
        has_gt = self.labels_true is not None
        n_plots = (1 if has_gt else 0) + len(alg_keys)
        if n_plots == 0:
            return
        n_cols = min(3, n_plots)
        n_rows = (n_plots + n_cols - 1) // n_cols
        
        fig = plt.figure(figsize=(6 * n_cols, 5 * n_rows))
        plot_idx = 1
        
        if has_gt:
            ax1 = plt.subplot(n_rows, n_cols, plot_idx)
            scatter1 = ax1.scatter(X_2d[:, 0], X_2d[:, 1], 
                                  c=self.labels_true, cmap='tab10',
                                  s=30, alpha=0.6, edgecolors='black', linewidth=0.5)
            ax1.set_title('Labels Verdaderas (Ground Truth)', 
                         fontsize=13, fontweight='bold')
            ax1.set_xlabel(f'{embedding_method.upper()}-1', fontsize=11)
            ax1.set_ylabel(f'{embedding_method.upper()}-2', fontsize=11)
            plt.colorbar(scatter1, ax=ax1)
            plot_idx += 1
        
        for alg_name in alg_keys:
            labels = self.clustering_results[alg_name]
            ax = plt.subplot(n_rows, n_cols, plot_idx)
            colors = labels.copy().astype(float)
            outlier_mask = labels == -1
            
            scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], 
                               c=colors, cmap='tab10',
                               s=30, alpha=0.6, edgecolors='black', linewidth=0.5)
            
            if outlier_mask.any():
                ax.scatter(X_2d[outlier_mask, 0], X_2d[outlier_mask, 1],
                          c='red', s=50, alpha=0.8, marker='x', linewidth=2,
                          label='Outliers')
                ax.legend()
            
            title = f'{alg_name.upper()}'
            if alg_name in self.metrics:
                sil = self.metrics[alg_name]['silhouette']
                title += f'\nSilhouette: {sil:.3f}'
            
            ax.set_title(title, fontsize=13, fontweight='bold')
            ax.set_xlabel(f'{embedding_method.upper()}-1', fontsize=11)
            ax.set_ylabel(f'{embedding_method.upper()}-2', fontsize=11)
            plt.colorbar(scatter, ax=ax)
            plot_idx += 1
        
        plt.tight_layout()
        if show:
            plt.show()
        else:
            plt.close(fig)
    
    def visualize_outlier_scores(self, show=False):
        """
        Visualiza distribución de scores GLOSH de HDBSCAN
        """
        if not MATPLOTLIB_AVAILABLE:
            print("✗ Matplotlib no disponible")
            return
        if 'hdbscan_outlier_scores' not in self.clustering_results:
            print("✗ HDBSCAN outlier scores no disponibles")
            return
        
        scores = np.asarray(self.clustering_results['hdbscan_outlier_scores'], dtype=float)
        scores_clean = np.where(np.isfinite(scores), scores, 0.0)
        labels = self.clustering_results['hdbscan']
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        threshold_95 = float(np.nanpercentile(scores_clean, 95))
        axes[0].hist(scores_clean, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
        axes[0].axvline(threshold_95, color='red', linestyle='--', 
                       linewidth=2, label='Percentil 95')
        axes[0].set_xlabel('GLOSH Outlier Score', fontsize=12)
        axes[0].set_ylabel('Frecuencia', fontsize=12)
        axes[0].set_title('Distribución de Scores de Anomalía (GLOSH)', 
                         fontsize=13, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        top_n = min(50, len(scores_clean))
        sorted_indices = np.argsort(scores_clean)[::-1][:top_n]
        top_scores = scores_clean[sorted_indices]
        
        colors = ['red' if labels[i] == -1 else 'steelblue' for i in sorted_indices]
        
        axes[1].bar(range(top_n), top_scores, color=colors, alpha=0.7, edgecolor='black')
        axes[1].set_xlabel('Índice de Punto', fontsize=12)
        axes[1].set_ylabel('GLOSH Score', fontsize=12)
        axes[1].set_title(f'Top {top_n} Puntos con Mayor Score de Anomalía', 
                         fontsize=13, fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='y')
        
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='red', alpha=0.7, label='Outliers'),
                          Patch(facecolor='steelblue', alpha=0.7, label='Puntos Normales')]
        axes[1].legend(handles=legend_elements)
        
        plt.tight_layout()
        if show:
            plt.show()
        else:
            plt.close(fig)
        
        n_outliers = np.sum(labels == -1)
        high_scores = np.sum(scores_clean > threshold_95)
        
        print(f"\n✨ Estadísticas de Outliers:")
        print(f"  • Outliers detectados por HDBSCAN: {n_outliers}")
        print(f"  • Puntos con GLOSH > percentil 95: {high_scores}")
        print(f"  • Threshold percentil 95: {threshold_95:.4f}")
        print(f"  • Score máximo: {scores_clean.max():.4f}")
        print(f"  • Score promedio: {scores_clean.mean():.4f}")
    
    def visualize_density_estimation(self, embedding_method='umap', show=False):
        """
        Visualiza estimación de densidad con KDE
        """
        if not MATPLOTLIB_AVAILABLE:
            print("✗ Matplotlib no disponible")
            return
        if embedding_method not in self.embeddings:
            print(f"✗ Embedding {embedding_method} no disponible")
            return
        
        X_2d = self.embeddings[embedding_method]
        kde = KernelDensity(bandwidth=0.5, kernel='gaussian')
        kde.fit(X_2d)
        
        x_min, x_max = X_2d[:, 0].min() - 1, X_2d[:, 0].max() + 1
        y_min, y_max = X_2d[:, 1].min() - 1, X_2d[:, 1].max() + 1
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                            np.linspace(y_min, y_max, 200))
        
        Z = kde.score_samples(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        
        fig = plt.figure(figsize=(14, 6))
        ax0 = fig.add_subplot(1, 2, 1)
        
        contour = ax0.contourf(xx, yy, np.exp(Z), levels=20, cmap='viridis', alpha=0.8)
        ax0.scatter(X_2d[:, 0], X_2d[:, 1], c='white', s=5, alpha=0.3, edgecolors='black')
        ax0.set_title('Estimación de Densidad (KDE) - Contour Plot', 
                     fontsize=13, fontweight='bold')
        ax0.set_xlabel(f'{embedding_method.upper()}-1', fontsize=11)
        ax0.set_ylabel(f'{embedding_method.upper()}-2', fontsize=11)
        plt.colorbar(contour, ax=ax0, label='Densidad')
        
        ax3d = fig.add_subplot(1, 2, 2, projection='3d')
        surf = ax3d.plot_surface(xx, yy, np.exp(Z), cmap='viridis', alpha=0.8,
                                edgecolor='none', antialiased=True)
        ax3d.set_title('Estimación de Densidad (KDE) - 3D', 
                      fontsize=13, fontweight='bold')
        ax3d.set_xlabel(f'{embedding_method.upper()}-1', fontsize=10)
        ax3d.set_ylabel(f'{embedding_method.upper()}-2', fontsize=10)
        ax3d.set_zlabel('Densidad', fontsize=10)
        ax3d.view_init(elev=30, azim=45)
        plt.colorbar(surf, ax=ax3d, shrink=0.5, aspect=5)
        
        plt.tight_layout()
        if show:
            plt.show()
        else:
            plt.close(fig)
    
    def compare_algorithms(self, show=False):
        """
        Genera visualizaciones comparativas de todos los algoritmos
        """
        if not self.metrics:
            print("✗ No hay métricas calculadas. Ejecutar perform_clustering primero.")
            return
        
        print(f"\n{'='*60}")
        print("COMPARACIÓN DE ALGORITMOS")
        print(f"{'='*60}")
        
        df_metrics = pd.DataFrame(self.metrics).T
        print("\n", df_metrics.round(3))
        
        df_norm = df_metrics.copy()
        df_norm['silhouette_norm'] = df_norm['silhouette']
        max_dbi = df_norm['davies_bouldin'].max()
        max_chi = df_norm['calinski_harabasz'].max()
        df_norm['dbi_norm'] = 1.0 - (df_norm['davies_bouldin'] / max_dbi) if max_dbi > 0 else 1.0
        df_norm['chi_norm'] = (df_norm['calinski_harabasz'] / max_chi) if max_chi > 0 else 1.0
        
        if 'ari' in df_norm.columns and 'nmi' in df_norm.columns:
            df_norm['overall_score'] = (
                df_norm['silhouette_norm'] + df_norm['dbi_norm'] + df_norm['chi_norm'] + df_norm['ari'] + df_norm['nmi']
            ) / 5.0
        else:
            df_norm['overall_score'] = (
                df_norm['silhouette_norm'] + df_norm['dbi_norm'] + df_norm['chi_norm']
            ) / 3.0
        
        overall_sorted = df_norm['overall_score'].sort_values(ascending=True)
        
        if MATPLOTLIB_AVAILABLE:
            fig = plt.figure(figsize=(16, 10))
            
            ax1 = plt.subplot(2, 3, 1)
            df_metrics[['silhouette', 'davies_bouldin', 'calinski_harabasz']].plot(
                kind='bar', ax=ax1, rot=45)
            ax1.set_title('Métricas Intrínsecas', fontsize=13, fontweight='bold')
            ax1.set_ylabel('Score', fontsize=11)
            ax1.legend(loc='best')
            ax1.grid(True, alpha=0.3, axis='y')
            
            ax2 = plt.subplot(2, 3, 2)
            algorithms = list(df_metrics.index)
            silhouette_scores = df_metrics['silhouette'].values
            colors = plt.cm.viridis(np.linspace(0, 1, len(algorithms)))
            ax2.barh(algorithms, silhouette_scores, color=colors, alpha=0.8, edgecolor='black')
            ax2.set_xlabel('Silhouette Score', fontsize=11)
            ax2.set_title('Comparación Silhouette Score', fontsize=13, fontweight='bold')
            ax2.grid(True, alpha=0.3, axis='x')
            ax2.axvline(0.5, color='red', linestyle='--', alpha=0.5, label='Threshold 0.5')
            ax2.legend()
            
            ax3 = plt.subplot(2, 3, 3)
            dbi_scores = df_metrics['davies_bouldin'].values
            colors_dbi = ['green' if x < 1.0 else 'orange' if x < 1.5 else 'red' for x in dbi_scores]
            ax3.barh(algorithms, dbi_scores, color=colors_dbi, alpha=0.8, edgecolor='black')
            ax3.set_xlabel('Davies-Bouldin Index', fontsize=11)
            ax3.set_title('DBI - Menor es Mejor', fontsize=13, fontweight='bold')
            ax3.grid(True, alpha=0.3, axis='x')
            ax3.invert_xaxis()
            
            if 'ari' in df_metrics.columns and 'nmi' in df_metrics.columns:
                ax4 = plt.subplot(2, 3, 4)
                df_metrics[['ari', 'nmi']].plot(kind='bar', ax=ax4, rot=45, color=['skyblue', 'coral'])
                ax4.set_title('Métricas Extrínsecas (vs Ground Truth)', fontsize=13, fontweight='bold')
                ax4.set_ylabel('Score', fontsize=11)
                ax4.legend(['ARI', 'NMI'])
                ax4.grid(True, alpha=0.3, axis='y')
                ax4.set_ylim([0, 1])
                
                ax5 = plt.subplot(2, 3, 5, projection='polar')
                metrics_to_plot = ['silhouette', 'ari', 'nmi']
                available_metrics = [m for m in metrics_to_plot if m in df_metrics.columns]
                angles = np.linspace(0, 2 * np.pi, len(available_metrics), endpoint=False).tolist()
                angles += angles[:1]
                for alg in algorithms[:3]:
                    values = df_metrics.loc[alg, available_metrics].values.tolist()
                    values += values[:1]
                    ax5.plot(angles, values, 'o-', linewidth=2, label=alg)
                    ax5.fill(angles, values, alpha=0.15)
                ax5.set_xticks(angles[:-1])
                ax5.set_xticklabels(available_metrics)
                ax5.set_ylim(0, 1)
                ax5.set_title('Comparación Multidimensional', fontsize=13, fontweight='bold', pad=20)
                ax5.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
                ax5.grid(True)
            
            ax6 = plt.subplot(2, 3, 6)
            colors_rank = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(overall_sorted)))
            ax6.barh(overall_sorted.index, overall_sorted.values, color=colors_rank, alpha=0.8, edgecolor='black')
            ax6.set_xlabel('Score Combinado (normalizado)', fontsize=11)
            ax6.set_title('Ranking General de Algoritmos', fontsize=13, fontweight='bold')
            ax6.grid(True, alpha=0.3, axis='x')
            for i, (idx, val) in enumerate(overall_sorted.items()):
                ax6.text(val + 0.01, i, f'{val:.3f}', va='center', fontsize=10, fontweight='bold')
            
            plt.tight_layout()
            if show:
                plt.show()
            else:
                plt.close(fig)
        
        print(f"\n👑 RANKING DE ALGORITMOS:")
        for i, (alg, score) in enumerate(list(overall_sorted.items())[::-1], 1):
            print(f"  {i}. {alg.upper()}: {score:.3f}")
        return df_norm
    
    def analyze_stability(self, n_iterations=10, noise_levels=None, show=False):
        """
        Analiza la estabilidad de los algoritmos con diferentes niveles de ruido
        """
        if noise_levels is None:
            noise_levels = [0.0, 0.1, 0.2, 0.3]
        print(f"\n{'='*60}")
        print("ANÁLISIS DE ROBUSTEZ Y ESTABILIDAD")
        print(f"{'='*60}")
        
        X_original = self.embeddings.get('umap', self.data)
        rng = np.random.default_rng(self.random_state)
        algs = ['kmeans', 'spectral'] + (['hdbscan'] if HDBSCAN_AVAILABLE else [])
        results = {alg: {noise: [] for noise in noise_levels} for alg in algs}
        metric_name = 'ARI' if self.labels_true is not None else 'Silhouette'
        
        def _score(X_mat, preds):
            if self.labels_true is not None:
                # Evaluar sobre todos los puntos (ruido -1 penalizado equitativamente como clase aparte)
                return adjusted_rand_score(self.labels_true, preds)
            mask = preds != -1
            if mask.sum() > 2 and len(np.unique(preds[mask])) > 1:
                return silhouette_score(X_mat[mask], preds[mask])
            return np.nan
        
        for noise_level in noise_levels:
            print(f"\n→ Nivel de ruido: {noise_level:.1f}")
            for iteration in range(n_iterations):
                X_noisy = X_original + rng.normal(0.0, noise_level, X_original.shape)
                
                kmeans = MiniBatchKMeans(n_clusters=self.n_clusters, random_state=self.random_state + iteration)
                labels_km = kmeans.fit_predict(X_noisy)
                if len(np.unique(labels_km)) > 1:
                    s = _score(X_noisy, labels_km)
                    if np.isfinite(s):
                        results['kmeans'][noise_level].append(s)
                
                spectral = SpectralClustering(n_clusters=self.n_clusters, random_state=self.random_state + iteration)
                labels_sp = spectral.fit_predict(X_noisy)
                if len(np.unique(labels_sp)) > 1:
                    s = _score(X_noisy, labels_sp)
                    if np.isfinite(s):
                        results['spectral'][noise_level].append(s)
                
                if HDBSCAN_AVAILABLE:
                    hdb = hdbscan.HDBSCAN(min_cluster_size=min(15, max(2, len(X_noisy) // 5)))
                    labels_hdb = hdb.fit_predict(X_noisy)
                    if len(np.unique(labels_hdb[labels_hdb != -1])) > 1:
                        s = _score(X_noisy, labels_hdb)
                        if np.isfinite(s):
                            results['hdbscan'][noise_level].append(s)
            print(f"  Iteraciones completadas: {n_iterations}")
        
        if MATPLOTLIB_AVAILABLE:
            fig, axes = plt.subplots(1, 2, figsize=(15, 5))
            ax1 = axes[0]
            for alg in results.keys():
                means = [np.mean(results[alg][noise]) if results[alg][noise] else 0 for noise in noise_levels]
                stds = [np.std(results[alg][noise]) if results[alg][noise] else 0 for noise in noise_levels]
                ax1.errorbar(noise_levels, means, yerr=stds, marker='o', linewidth=2, markersize=8, capsize=5, label=alg.upper())
            ax1.set_xlabel('Nivel de Ruido', fontsize=12)
            ax1.set_ylabel(f'{metric_name} Score (media ± std)', fontsize=12)
            ax1.set_title('Robustez ante Ruido', fontsize=13, fontweight='bold')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            ax1.set_ylim([0, 1])
            
            ax2 = axes[1]
            positions = np.arange(len(noise_levels))
            width = 0.25
            for i, alg in enumerate(results.keys()):
                data = [results[alg][noise] if results[alg][noise] else [0.0] for noise in noise_levels]
                bp = ax2.boxplot(
                    data,
                    positions=positions + i * width,
                    widths=width * 0.8,
                    patch_artist=True,
                    tick_labels=[f'{n:.1f}' if i == 0 else '' for n in noise_levels],
                )
                for patch in bp['boxes']:
                    patch.set_facecolor(plt.cm.Set3(i))
            ax2.set_xlabel('Nivel de Ruido', fontsize=12)
            ax2.set_ylabel(f'{metric_name} Score', fontsize=12)
            ax2.set_title(f'Distribución de {metric_name} por Nivel de Ruido', fontsize=13, fontweight='bold')
            ax2.legend([plt.Line2D([0], [0], color=plt.cm.Set3(i), linewidth=5) for i in range(len(results))],
                       [alg.upper() for alg in results.keys()])
            ax2.grid(True, alpha=0.3, axis='y')
            plt.tight_layout()
            if show:
                plt.show()
            else:
                plt.close(fig)
        
        print("\n📉 DEGRADACIÓN DE PERFORMANCE:")
        for alg in results.keys():
            score_clean = np.mean(results[alg][noise_levels[0]]) if results[alg][noise_levels[0]] else 0
            score_noisy = np.mean(results[alg][max(noise_levels)]) if results[alg][max(noise_levels)] else 0
            degradation = (score_clean - score_noisy) / score_clean * 100 if score_clean > 0 else 0
            print(f"  {alg.upper()}: {degradation:.1f}% (de {score_clean:.3f} a {score_noisy:.3f})")
        return results
    
    def create_confusion_matrix(self, algorithm='spectral', show=False):
        """
        Crea matriz de confusión alineando etiquetas con el algoritmo Húngaro
        """
        if algorithm not in self.clustering_results:
            print(f"✗ Algoritmo {algorithm} no disponible")
            return None, None
        if self.labels_true is None:
            print("✗ No hay ground truth (labels_true=None) para matriz de confusión")
            return None, None
        
        labels_pred = self.clustering_results[algorithm]
        labels_true = self.labels_true
        
        mask = (labels_pred != -1) & (labels_true != -1)
        if mask.sum() == 0:
            print("✗ No hay puntos válidos fuera de ruido (-1)")
            return None, None
        labels_pred_filtered = np.asarray(labels_pred[mask])
        labels_true_filtered = np.asarray(labels_true[mask])
        
        # Alineamiento Húngaro entre clusters predichos y verdaderos
        unique_true = np.unique(labels_true_filtered)
        unique_pred = np.unique(labels_pred_filtered)
        t_to_idx = {val: i for i, val in enumerate(unique_true)}
        p_to_idx = {val: i for i, val in enumerate(unique_pred)}
        contingency = np.zeros((len(unique_true), len(unique_pred)), dtype=int)
        for t_val, p_val in zip(labels_true_filtered, labels_pred_filtered):
            contingency[t_to_idx[t_val], p_to_idx[p_val]] += 1
        row_ind, col_ind = linear_sum_assignment(-contingency)
        pred_to_true = {unique_pred[c]: unique_true[r] for r, c in zip(row_ind, col_ind)}
        aligned_pred = np.array([pred_to_true.get(p, p) for p in labels_pred_filtered])
        
        cm = confusion_matrix(labels_true_filtered, aligned_pred, labels=unique_true)
        
        if MATPLOTLIB_AVAILABLE:
            fig, ax = plt.subplots(figsize=(10, 8))
            if SEABORN_AVAILABLE:
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar_kws={'label': 'Frecuencia'},
                           linewidths=1, linecolor='black', ax=ax,
                           xticklabels=unique_true, yticklabels=unique_true)
            else:
                ax.imshow(cm, cmap='Blues')
            ax.set_xlabel('Clusters Predichos (alineados)', fontsize=12)
            ax.set_ylabel('Clusters Verdaderos', fontsize=12)
            ax.set_title(f'Matriz de Confusión - {algorithm.upper()}', fontsize=14, fontweight='bold')
            plt.tight_layout()
            if show:
                plt.show()
            else:
                plt.close(fig)
        
        from sklearn.metrics import precision_recall_fscore_support
        precision, recall, f1, support = precision_recall_fscore_support(
            labels_true_filtered, aligned_pred, labels=unique_true, zero_division=0)
        
        print(f"\n✨ MÉTRICAS POR CLUSTER ({algorithm.upper()}):")
        print(f"{'Cluster':<10} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}")
        print("-" * 60)
        for i in range(len(precision)):
            print(f"{unique_true[i]:<10} {precision[i]:<12.3f} {recall[i]:<12.3f} {f1[i]:<12.3f} {support[i]:<10}")
        
        accuracy = float(np.sum(np.diag(cm)) / np.sum(cm))
        print(f"\n✓ Precisión Global: {accuracy:.3f}")
        return cm, accuracy
    
    def plot_interactive_3d(self, embedding_method='umap', show=False):
        """
        Crea visualización interactiva 3D con Plotly (si está disponible)
        """
        if not PLOTLY_AVAILABLE:
            print("✗ Plotly no disponible. Instalar con: pip install plotly")
            return None
        
        if embedding_method == 'umap' and UMAP_AVAILABLE:
            print("→ Generando embedding 3D con UMAP...")
            reducer = umap.UMAP(n_components=3, n_neighbors=min(30, max(2, len(self.data) - 1)), min_dist=0.1,
                               random_state=self.random_state)
            X_3d = reducer.fit_transform(self.data)
        else:
            print("→ Usando PCA para reducción 3D...")
            pca = PCA(n_components=min(3, self.data.shape[1]), random_state=self.random_state)
            X_3d = pca.fit_transform(self.data)
        
        algorithms = [alg for alg in self.clustering_results.keys() if '_outlier' not in alg and '_probs' not in alg]
        has_gt = self.labels_true is not None
        total_cols = len(algorithms) + (1 if has_gt else 0)
        if total_cols == 0:
            return None
        titles = (['Ground Truth'] if has_gt else []) + [alg.upper() for alg in algorithms]
        
        fig = make_subplots(
            rows=1, cols=total_cols,
            subplot_titles=titles,
            specs=[[{'type': 'scatter3d'}] * total_cols],
            horizontal_spacing=0.05
        )
        
        col_offset = 1
        if has_gt:
            scatter_true = go.Scatter3d(
                x=X_3d[:, 0], y=X_3d[:, 1], z=X_3d[:, 2],
                mode='markers',
                marker=dict(size=3, color=self.labels_true, colorscale='Viridis', showscale=True, colorbar=dict(x=-0.1)),
                text=[f'Label: {l}' for l in self.labels_true],
                hoverinfo='text',
                name='Ground Truth'
            )
            fig.add_trace(scatter_true, row=1, col=1)
            col_offset = 2
        
        for idx, alg in enumerate(algorithms):
            labels = self.clustering_results[alg]
            scatter = go.Scatter3d(
                x=X_3d[:, 0], y=X_3d[:, 1], z=X_3d[:, 2],
                mode='markers',
                marker=dict(size=3, color=labels, colorscale='Plotly3', showscale=False),
                text=[f'Cluster: {l}' for l in labels],
                hoverinfo='text',
                name=alg.upper()
            )
            fig.add_trace(scatter, row=1, col=idx + col_offset)
        
        fig.update_layout(
            title_text="Visualización Interactiva 3D - Manifold Learning",
            title_font_size=16,
            showlegend=False,
            height=600,
            margin=dict(l=0, r=0, b=0, t=40)
        )
        
        if show:
            fig.show()
        print("✓ Visualización 3D interactiva generada")
        return fig
    
    def generate_full_report(self, output_path: Optional[str] = 'unsupervised_analysis_report.txt'):
        """
        Genera un reporte completo del análisis
        """
        print(f"\n{'='*60}")
        print("REPORTE COMPLETO DE ANÁLISIS")
        print(f"{'='*60}")
        
        report = []
        report.append(f"\n1. DATOS:")
        report.append(f"   • Muestras: {self.data.shape[0]}")
        report.append(f"   • Características: {self.data.shape[1]}")
        if self.labels_true is not None:
            report.append(f"   • Clusters verdaderos: {len(np.unique(self.labels_true[self.labels_true != -1]))}")
        else:
            report.append("   • Clusters verdaderos: N/A (sin etiquetas supervisoras)")
        
        report.append(f"\n2. MANIFOLD LEARNING:")
        for method, embedding in self.embeddings.items():
            report.append(f"   • {method.upper()}: {embedding.shape}")
        
        report.append(f"\n3. ALGORITMOS DE CLUSTERING:")
        for alg in self.clustering_results.keys():
            if '_outlier' in alg or '_probs' in alg:
                continue
            labels = self.clustering_results[alg]
            n_clusters = len(np.unique(labels[labels != -1]))
            n_outliers = np.sum(labels == -1)
            report.append(f"   • {alg.upper()}: {n_clusters} clusters, {n_outliers} outliers")
        
        report.append(f"\n4. MÉTRICAS DE EVALUACIÓN:")
        if self.metrics:
            df_metrics = pd.DataFrame(self.metrics).T
            report.append("\n" + df_metrics.round(3).to_string())
        
        report.append(f"\n5. MEJOR ALGORITMO:")
        if self.metrics:
            best_alg = max(self.metrics.keys(), key=lambda k: self.metrics[k].get('silhouette', 0))
            best_score = self.metrics[best_alg]['silhouette']
            report.append(f"   • {best_alg.upper()} (Silhouette: {best_score:.3f})")
        
        full_report = '\n'.join(report)
        print(full_report)
        
        if output_path is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(full_report)
            print(f"\n✓ Reporte guardado en: {output_path}")
        
        return full_report


# =============================================================================
# PIPELINE PRINCIPAL DE EJECUCIÓN
# =============================================================================

def main(dataset_type='varied', n_samples=1000, output_dir='.', show=False, no_plots=False):
    """
    Pipeline completo de análisis no supervisado
    """
    print("""
    ╔══════════════════════════════════════════════════════════════════════╗
    ║  SISTEMA AVANZADO DE ANÁLISIS NO SUPERVISADO                         ║
    ║  Manifold Learning • Clustering • Validación por Densidad            ║
    ╚══════════════════════════════════════════════════════════════════════╝
    """)
    
    analyzer = AdvancedUnsupervisedAnalysis(n_clusters=5, random_state=42)
    
    print("\n" + "="*60)
    print("PASO 1: GENERACIÓN DE DATOS")
    print("="*60)
    X, y = analyzer.generate_synthetic_data(n_samples=n_samples, dataset_type=dataset_type, noise=0.05)
    
    print("\n" + "="*60)
    print("PASO 2: MANIFOLD LEARNING")
    print("="*60)
    methods = ['pca', 'umap'] if UMAP_AVAILABLE else ['pca']
    analyzer.perform_manifold_learning(methods=methods)
    
    best_nn = 30
    if UMAP_AVAILABLE:
        print("\n" + "="*60)
        print("PASO 3: OPTIMIZACIÓN DE HIPERPARÁMETROS")
        print("="*60)
        _, opt_nn = analyzer.optimize_umap_parameters(n_neighbors_range=[5, 15, 30, 50, 100], show=show)
        if opt_nn:
            best_nn = opt_nn
            analyzer.perform_manifold_learning(methods=['umap'], umap_n_neighbors=best_nn)
    
    print("\n" + "="*60)
    print("PASO 4: HEURÍSTICA EIGENGAP")
    print("="*60)
    optimal_k, eigenvalues, gaps = analyzer.compute_eigengap(max_k=10, show=show)
    
    print("\n" + "="*60)
    print("PASO 5: CLUSTERING COMPARATIVO")
    print("="*60)
    algorithms = ['kmeans', 'spectral', 'gmm']
    if HDBSCAN_AVAILABLE:
        algorithms.append('hdbscan')
    emb_method = 'umap' if 'umap' in analyzer.embeddings else 'pca'
    analyzer.perform_clustering(embedding_method=emb_method, algorithms=algorithms)
    
    if not no_plots:
        print("\n" + "="*60)
        print("PASO 6: VISUALIZACIONES")
        print("="*60)
        analyzer.visualize_manifold(embedding_method=emb_method, show=show)
        if HDBSCAN_AVAILABLE:
            analyzer.visualize_outlier_scores(show=show)
        analyzer.visualize_density_estimation(embedding_method=emb_method, show=show)
    
    print("\n" + "="*60)
    print("PASO 7: COMPARACIÓN DE ALGORITMOS")
    print("="*60)
    analyzer.compare_algorithms(show=show and not no_plots)
    
    print("\n" + "="*60)
    print("PASO 8: ANÁLISIS DE ROBUSTEZ")
    print("="*60)
    analyzer.analyze_stability(n_iterations=5, noise_levels=[0.0, 0.1, 0.2, 0.3], show=show and not no_plots)
    
    print("\n" + "="*60)
    print("PASO 9: MATRIZ DE CONFUSIÓN")
    print("="*60)
    analyzer.create_confusion_matrix(algorithm='spectral', show=show and not no_plots)
    
    if PLOTLY_AVAILABLE and not no_plots:
        print("\n" + "="*60)
        print("PASO 10: VISUALIZACIÓN 3D INTERACTIVA")
        print("="*60)
        analyzer.plot_interactive_3d(embedding_method=emb_method, show=show)
    
    print("\n" + "="*60)
    print("PASO 11: REPORTE FINAL")
    print("="*60)
    report_path = str(Path(output_dir) / 'unsupervised_analysis_report.txt')
    analyzer.generate_full_report(output_path=report_path)
    
    print(f"\n{'='*60}")
    print("✓ ANÁLISIS COMPLETADO EXITOSAMENTE")
    print(f"{'='*60}\n")
    
    return analyzer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sistema Avanzado de Análisis No Supervisado")
    parser.add_argument("--dataset", choices=["blobs", "moons", "circles", "varied"], default="varied")
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    main(
        dataset_type=args.dataset,
        n_samples=args.n_samples,
        output_dir=args.output_dir,
        show=args.show,
        no_plots=args.no_plots,
    )