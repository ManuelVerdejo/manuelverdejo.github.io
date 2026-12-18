"""
Hybrid Movie Recommendation System
==================================
Combines collaborative filtering (TruncatedSVD matrix factorization + item-KNN
cosine similarity, with optional scikit-surprise backend) and content-based
TF-IDF genre/tag cosine similarity, with leak-free train/test splitting,
diversity-aware re-ranking, and Cold-Start mitigation.
"""

import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import KFold, train_test_split

try:
    from surprise import Dataset, Reader, SVD
    SURPRISE_AVAILABLE = True
except Exception:
    Dataset = None
    Reader = None
    SVD = None
    SURPRISE_AVAILABLE = False

GENRES = ["Action", "Comedy", "Drama", "Thriller", "Romance", "Sci-Fi", "Horror", "Adventure"]


def generate_synthetic_ratings(
    n_users: int = 120,
    n_items: int = 80,
    n_ratings: int = 2400,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Generate a deterministic MovieLens-style ratings DataFrame and item metadata."""
    rng = np.random.default_rng(seed)
    item_ids = [str(i) for i in range(1, n_items + 1)]
    user_ids = [str(u) for u in range(1, n_users + 1)]

    item_metadata = {}
    item_genre_vec = {}
    for iid in item_ids:
        n_g = int(rng.integers(1, 4))
        chosen = sorted(rng.choice(GENRES, size=n_g, replace=False).tolist())
        item_metadata[iid] = {
            "genres": chosen,
            "release_year": int(rng.integers(1980, 2025)),
            "avg_rating": round(float(rng.uniform(2.3, 4.6)), 3),
        }
        item_genre_vec[iid] = rng.normal(0, 1, size=len(GENRES))

    user_pref = {uid: rng.normal(0, 1, size=len(GENRES)) for uid in user_ids}
    seen_pairs = set()
    rows = []
    attempts = 0
    max_attempts = n_ratings * 6
    while len(rows) < n_ratings and attempts < max_attempts:
        attempts += 1
        uid = user_ids[int(rng.integers(0, n_users))]
        iid = item_ids[int(rng.integers(0, n_items))]
        if (uid, iid) in seen_pairs:
            continue
        seen_pairs.add((uid, iid))
        affinity = float(np.dot(user_pref[uid], item_genre_vec[iid]))
        raw_r = 3.2 + 0.45 * affinity + float(rng.normal(0, 0.55))
        rating = float(np.clip(round(raw_r * 2.0) / 2.0, 1.0, 5.0))
        rows.append({"user_id": uid, "item_id": iid, "rating": rating, "timestamp": 1700000000 + len(rows)})

    return pd.DataFrame(rows), item_metadata


class DataManager:
    """Handles dataset loading, leak-free train/test split, and deterministic metadata."""

    def __init__(self, test_size: float = 0.2, random_state: int = 42):
        self.test_size = test_size
        self.random_state = random_state
        self.ratings_df: pd.DataFrame | None = None
        self.train_df: pd.DataFrame | None = None
        self.test_df: pd.DataFrame | None = None
        self.item_metadata: dict[str, dict] = {}
        self.user_rated_items: dict[str, set[str]] = defaultdict(set)

    def load_data(
        self,
        ratings_df: pd.DataFrame | None = None,
        item_metadata: dict[str, dict] | None = None,
        synthetic: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        if ratings_df is not None:
            df = ratings_df.copy()
            df["user_id"] = df["user_id"].astype(str)
            df["item_id"] = df["item_id"].astype(str)
            df["rating"] = df["rating"].astype(float)
        elif not synthetic and SURPRISE_AVAILABLE:
            try:
                ds = Dataset.load_builtin("ml-100k", prompt=False)
                df = pd.DataFrame(ds.raw_ratings, columns=["user_id", "item_id", "rating", "timestamp"])
                df["user_id"] = df["user_id"].astype(str)
                df["item_id"] = df["item_id"].astype(str)
                df["rating"] = df["rating"].astype(float)
            except Exception:
                df, syn_meta = generate_synthetic_ratings(seed=self.random_state)
                if item_metadata is None:
                    item_metadata = syn_meta
        else:
            df, syn_meta = generate_synthetic_ratings(seed=self.random_state)
            if item_metadata is None:
                item_metadata = syn_meta

        self.ratings_df = df
        self.train_df, self.test_df = train_test_split(
            df, test_size=self.test_size, random_state=self.random_state
        )
        self.train_df = self.train_df.reset_index(drop=True)
        self.test_df = self.test_df.reset_index(drop=True)

        self.user_rated_items = defaultdict(set)
        for uid, iid in zip(self.train_df["user_id"], self.train_df["item_id"]):
            self.user_rated_items[str(uid)].add(str(iid))

        if item_metadata is not None:
            self.item_metadata = dict(item_metadata)
        else:
            self._build_deterministic_metadata(sorted(df["item_id"].unique()))

        return self.train_df, self.test_df

    def _build_deterministic_metadata(self, sorted_item_ids: list[str]) -> None:
        rng = np.random.default_rng(self.random_state)
        self.item_metadata = {}
        for iid in sorted_item_ids:
            n_g = int(rng.integers(1, 4))
            selected = sorted(rng.choice(GENRES, size=n_g, replace=False).tolist())
            self.item_metadata[iid] = {
                "genres": selected,
                "release_year": int(rng.integers(1980, 2025)),
                "avg_rating": round(float(rng.uniform(2.2, 4.6)), 3),
            }

    def get_item_metadata(self, raw_item_id: str) -> dict:
        return self.item_metadata.get(
            str(raw_item_id),
            {"genres": ["Unknown"], "release_year": 2000, "avg_rating": 3.0},
        )


class HybridCollaborativeContentModel:
    """
    Hybrid predictor combining:
    1. Collaborative Filtering: TruncatedSVD latent factors + item-KNN cosine residuals
    2. Content-Based Filtering: TF-IDF over item genres/metadata + cosine similarity
    """

    def __init__(
        self,
        n_factors: int = 20,
        reg: float = 0.05,
        knn_weight: float = 0.25,
        cf_weight: float = 0.75,
        random_state: int = 42,
    ):
        self.n_factors = n_factors
        self.reg = reg
        self.knn_weight = knn_weight
        self.cf_weight = cf_weight
        self.random_state = random_state

        self.global_mean = 3.0
        self.user_bias: dict[str, float] = {}
        self.item_bias: dict[str, float] = {}
        self.user_to_idx: dict[str, int] = {}
        self.item_to_idx: dict[str, int] = {}
        self.idx_to_item: list[str] = []
        self.svd_pred_matrix: np.ndarray | None = None
        self.item_sim_cf: np.ndarray | None = None
        self.item_sim_content: np.ndarray | None = None
        self.user_train_ratings: dict[str, dict[str, float]] = defaultdict(dict)

    def fit(self, train_df: pd.DataFrame, item_metadata: dict[str, dict]) -> "HybridCollaborativeContentModel":
        users = sorted(train_df["user_id"].astype(str).unique())
        items = sorted(set(train_df["item_id"].astype(str).unique()) | set(item_metadata.keys()))
        self.user_to_idx = {u: i for i, u in enumerate(users)}
        self.item_to_idx = {it: j for j, it in enumerate(items)}
        self.idx_to_item = items

        self.global_mean = float(train_df["rating"].mean()) if len(train_df) else 3.0
        self.user_train_ratings = defaultdict(dict)
        for u, it, r in zip(train_df["user_id"], train_df["item_id"], train_df["rating"]):
            self.user_train_ratings[str(u)][str(it)] = float(r)

        # Regularized user/item biases
        u_grp = train_df.groupby("user_id")["rating"].agg(["sum", "count"])
        self.user_bias = {
            str(u): float((row["sum"] - row["count"] * self.global_mean) / (row["count"] + 5.0 * (1.0 + self.reg)))
            for u, row in u_grp.iterrows()
        }
        i_grp = train_df.groupby("item_id")["rating"].agg(["sum", "count"])
        self.item_bias = {
            str(it): float((row["sum"] - row["count"] * self.global_mean) / (row["count"] + 5.0 * (1.0 + self.reg)))
            for it, row in i_grp.iterrows()
        }

        n_u, n_i = len(users), len(items)
        rows_idx = [self.user_to_idx[str(u)] for u in train_df["user_id"]]
        cols_idx = [self.item_to_idx[str(it)] for it in train_df["item_id"]]
        residuals = [
            float(r) - (self.global_mean + self.user_bias.get(str(u), 0.0) + self.item_bias.get(str(it), 0.0))
            for u, it, r in zip(train_df["user_id"], train_df["item_id"], train_df["rating"])
        ]
        mat = csr_matrix((residuals, (rows_idx, cols_idx)), shape=(n_u, n_i))

        n_comp = max(1, min(self.n_factors, n_u - 1, n_i - 1))
        if n_u >= 2 and n_i >= 2:
            svd = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
            u_factors = svd.fit_transform(mat)
            self.svd_pred_matrix = u_factors @ svd.components_
            self.item_sim_cf = cosine_similarity(mat.T)
            np.fill_diagonal(self.item_sim_cf, 0.0)
        else:
            self.svd_pred_matrix = np.zeros((n_u, n_i))
            self.item_sim_cf = np.zeros((n_i, n_i))

        # Content TF-IDF cosine similarity over genres + release decade
        corpus = []
        for iid in items:
            meta = item_metadata.get(iid, {"genres": ["Unknown"], "release_year": 2000})
            decade = f"decade_{(int(meta.get('release_year', 2000)) // 10) * 10}"
            tokens = " ".join(g.replace("-", "_") for g in meta.get("genres", [])) + f" {decade}"
            corpus.append(tokens)
        tfidf = TfidfVectorizer()
        tfidf_mat = tfidf.fit_transform(corpus)
        self.item_sim_content = cosine_similarity(tfidf_mat)
        np.fill_diagonal(self.item_sim_content, 0.0)
        return self

    def predict_score(self, user_id: str, item_id: str) -> float:
        u = str(user_id)
        it = str(item_id)
        base = self.global_mean + self.user_bias.get(u, 0.0) + self.item_bias.get(it, 0.0)
        u_idx = self.user_to_idx.get(u)
        i_idx = self.item_to_idx.get(it)

        if u_idx is None or i_idx is None:
            return float(np.clip(base, 1.0, 5.0))

        svd_res = float(self.svd_pred_matrix[u_idx, i_idx])

        # Item-KNN & Content-based user profile scoring
        rated_items = self.user_train_ratings.get(u, {})
        knn_num, knn_den = 0.0, 0.0
        cnt_num, cnt_den = 0.0, 0.0
        for r_iid, r_val in rated_items.items():
            r_idx = self.item_to_idx.get(r_iid)
            if r_idx is None:
                continue
            r_res = r_val - (self.global_mean + self.user_bias.get(u, 0.0) + self.item_bias.get(r_iid, 0.0))
            sim_cf = float(self.item_sim_cf[i_idx, r_idx])
            if sim_cf > 0:
                knn_num += sim_cf * r_res
                knn_den += abs(sim_cf)
            sim_cnt = float(self.item_sim_content[i_idx, r_idx])
            if sim_cnt > 0:
                cnt_num += sim_cnt * r_res
                cnt_den += abs(sim_cnt)

        knn_res = (knn_num / knn_den) if knn_den > 1e-8 else 0.0
        cnt_res = (cnt_num / cnt_den) if cnt_den > 1e-8 else 0.0

        cf_score = base + (1.0 - self.knn_weight) * svd_res + self.knn_weight * knn_res
        content_score = base + cnt_res
        blended = self.cf_weight * cf_score + (1.0 - self.cf_weight) * content_score
        return float(np.clip(blended, 1.0, 5.0))

    def predict_df(self, test_df: pd.DataFrame) -> list[tuple[str, str, float, float]]:
        preds = []
        for u, it, r in zip(test_df["user_id"], test_df["item_id"], test_df["rating"]):
            est = self.predict_score(str(u), str(it))
            preds.append((str(u), str(it), float(r), est))
        return preds


class ModelTrainer:
    """Tunes HybridCollaborativeContentModel strictly on training data (no test leakage)."""

    def __init__(self, n_iter: int = 6, cv: int = 3, random_state: int = 42):
        self.n_iter = n_iter
        self.cv = cv
        self.random_state = random_state
        self.best_model: HybridCollaborativeContentModel | None = None
        self.best_params: dict | None = None
        self.best_cv_rmse: float | None = None

    def train_optimized_model(
        self,
        train_df: pd.DataFrame,
        item_metadata: dict[str, dict],
    ) -> HybridCollaborativeContentModel:
        rng = np.random.default_rng(self.random_state)
        candidates = [
            {
                "n_factors": int(nf),
                "reg": float(reg),
                "knn_weight": float(kw),
                "cf_weight": float(cw),
            }
            for nf in (8, 16, 32)
            for reg in (0.02, 0.1, 0.25)
            for kw in (0.2, 0.35)
            for cw in (0.7, 0.85)
        ]
        rng.shuffle(candidates)
        candidates = candidates[: max(1, min(self.n_iter, len(candidates)))]

        kf = KFold(n_splits=max(2, self.cv), shuffle=True, random_state=self.random_state)
        best_rmse = float("inf")
        best_cfg = candidates[0]

        for cfg in candidates:
            fold_rmses = []
            for tr_idx, va_idx in kf.split(train_df):
                tr_fold = train_df.iloc[tr_idx]
                va_fold = train_df.iloc[va_idx]
                m = HybridCollaborativeContentModel(**cfg, random_state=self.random_state)
                m.fit(tr_fold, item_metadata)
                preds = m.predict_df(va_fold)
                err = np.array([true_r - est for _, _, true_r, est in preds], dtype=float)
                fold_rmses.append(float(np.sqrt(np.mean(err ** 2))))
            mean_rmse = float(np.mean(fold_rmses))
            if mean_rmse < best_rmse:
                best_rmse = mean_rmse
                best_cfg = cfg

        self.best_params = best_cfg
        self.best_cv_rmse = best_rmse
        self.best_model = HybridCollaborativeContentModel(**best_cfg, random_state=self.random_state)
        self.best_model.fit(train_df, item_metadata)
        return self.best_model


class RecommendationEngine:
    """Generates unseen, diverse recommendations and cold-start fallbacks."""

    def __init__(self, model: HybridCollaborativeContentModel, data_manager: DataManager, max_candidates: int | None = None):
        self.model = model
        self.data_manager = data_manager
        self.max_candidates = max_candidates
        self.popularity_scores: dict[str, float] = {}
        self._calculate_popularity()

    def _calculate_popularity(self) -> None:
        item_stats: dict[str, dict[str, float]] = {}
        for iid, rating in zip(self.data_manager.train_df["item_id"], self.data_manager.train_df["rating"]):
            raw_id = str(iid)
            if raw_id not in item_stats:
                item_stats[raw_id] = {"sum": 0.0, "count": 0}
            item_stats[raw_id]["sum"] += float(rating)
            item_stats[raw_id]["count"] += 1

        for raw_id, st in item_stats.items():
            avg_r = st["sum"] / st["count"]
            self.popularity_scores[raw_id] = float(avg_r * np.log1p(st["count"]))

    def get_recommendations(
        self,
        user_id: str,
        n_recommendations: int = 10,
        diversity_threshold: float = 0.4,
    ) -> list[tuple[str, float]]:
        uid = str(user_id)
        rated_items = self.data_manager.user_rated_items.get(uid, set())
        all_items = set(self.data_manager.item_metadata.keys())
        candidates = sorted(all_items - rated_items)

        if not candidates:
            return self._get_popular_items_for_cold_start(n_recommendations, exclude=rated_items)

        if self.max_candidates:
            candidates = candidates[: self.max_candidates]

        if uid not in self.model.user_to_idx:
            return self._get_popular_items_for_cold_start(n_recommendations, exclude=rated_items)

        predictions = [(iid, self.model.predict_score(uid, iid)) for iid in candidates]
        predictions.sort(key=lambda x: (-x[1], x[0]))
        return self._apply_comprehensive_diversity(predictions, n_recommendations, diversity_threshold)

    def _apply_comprehensive_diversity(
        self,
        predictions: list[tuple[str, float]],
        n_recs: int,
        threshold: float,
    ) -> list[tuple[str, float]]:
        selected: list[tuple[str, float]] = []
        selected_ids: set[str] = set()
        deferred: list[tuple[str, float]] = []

        for raw_item_id, score in predictions:
            if len(selected) >= n_recs:
                break
            current_genres = set(self.data_manager.get_item_metadata(raw_item_id)["genres"])
            is_diverse = True
            for sel_id, _ in selected:
                sel_genres = set(self.data_manager.get_item_metadata(sel_id)["genres"])
                if current_genres and sel_genres:
                    union = len(current_genres | sel_genres)
                    overlap = len(current_genres & sel_genres) / union if union else 0.0
                    if overlap > threshold:
                        is_diverse = False
                        break
            if is_diverse:
                selected.append((raw_item_id, score))
                selected_ids.add(raw_item_id)
            else:
                deferred.append((raw_item_id, score))

        # Backfill from top-scoring deferred candidates so n_recs is fulfilled
        for item in deferred:
            if len(selected) >= n_recs:
                break
            if item[0] not in selected_ids:
                selected.append(item)
                selected_ids.add(item[0])

        return selected

    def _get_popular_items_for_cold_start(
        self,
        n_items: int,
        exclude: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        exclude = exclude or set()
        sorted_items = sorted(self.popularity_scores.items(), key=lambda x: (-x[1], x[0]))
        filtered = [(iid, sc) for iid, sc in sorted_items if iid not in exclude]
        return filtered[:n_items]

    def recommend_new_items(self, n_recommendations: int = 10, min_year: int = 2020) -> list[tuple[str, float]]:
        recent_items = [
            (iid, float(meta["avg_rating"]))
            for iid, meta in self.data_manager.item_metadata.items()
            if int(meta.get("release_year", 2000)) >= min_year
        ]
        recent_items.sort(key=lambda x: (-x[1], x[0]))
        return recent_items[:n_recommendations]


class AdvancedEvaluator:
    """Ranking & accuracy metrics with edge-case guards."""

    @staticmethod
    def calculate_rmse(predictions: list[tuple]) -> float:
        if not predictions:
            return 0.0
        err = np.array([p[2] - p[3] for p in predictions], dtype=float)
        return float(np.sqrt(np.mean(err ** 2)))

    @staticmethod
    def calculate_ndcg_at_k(predictions: list[tuple], k: int = 10, threshold: float = 3.5) -> float:
        user_est_true: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for p in predictions:
            uid, _, true_r, est = p[0], p[1], float(p[2]), float(p[3])
            user_est_true[str(uid)].append((est, true_r))

        ndcg_scores = []
        for user_ratings in user_est_true.values():
            if not user_ratings or k <= 0:
                continue
            user_ratings.sort(key=lambda x: x[0], reverse=True)
            dcg = 0.0
            for i, (_, true_r) in enumerate(user_ratings[:k]):
                gain = max(0.0, true_r - 1.0) if true_r >= threshold else 0.0
                dcg += gain / np.log2(i + 2)

            ideal_ratings = sorted((true_r for _, true_r in user_ratings), reverse=True)
            idcg = 0.0
            for i, true_r in enumerate(ideal_ratings[:k]):
                gain = max(0.0, true_r - 1.0) if true_r >= threshold else 0.0
                idcg += gain / np.log2(i + 2)

            if idcg > 0:
                ndcg_scores.append(dcg / idcg)

        return float(np.mean(ndcg_scores)) if ndcg_scores else 0.0

    @staticmethod
    def calculate_precision_recall(predictions: list[tuple], k: int = 10, threshold: float = 3.5) -> tuple[float, float]:
        user_est_true: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for p in predictions:
            uid, _, true_r, est = p[0], p[1], float(p[2]), float(p[3])
            user_est_true[str(uid)].append((est, true_r))

        precisions, recalls = [], []
        for user_ratings in user_est_true.values():
            user_ratings.sort(key=lambda x: x[0], reverse=True)
            top_k = user_ratings[:k]
            denom_k = min(k, len(top_k))
            if denom_k <= 0:
                continue

            relevant_items = sum(1 for _, true_r in user_ratings if true_r >= threshold)
            recommended_relevant = sum(1 for _, true_r in top_k if true_r >= threshold)

            precisions.append(recommended_relevant / denom_k)
            if relevant_items > 0:
                recalls.append(recommended_relevant / relevant_items)

        mean_p = float(np.mean(precisions)) if precisions else 0.0
        mean_r = float(np.mean(recalls)) if recalls else 0.0
        return mean_p, mean_r


class RecommendationSystemCoordinator:
    """Coordinates data loading, leak-free tuning, evaluation, and demos."""

    def __init__(self, test_size: float = 0.2, n_iter: int = 6, cv: int = 3, max_candidates: int | None = None, seed: int = 42):
        self.test_size = test_size
        self.n_iter = n_iter
        self.cv = cv
        self.max_candidates = max_candidates
        self.seed = seed
        self.data_manager: DataManager | None = None
        self.model_trainer: ModelTrainer | None = None
        self.recommendation_engine: RecommendationEngine | None = None
        self.evaluator = AdvancedEvaluator()

    def setup_system(self, synthetic: bool = False):
        self.data_manager = DataManager(test_size=self.test_size, random_state=self.seed)
        train_df, test_df = self.data_manager.load_data(synthetic=synthetic)

        self.model_trainer = ModelTrainer(n_iter=self.n_iter, cv=self.cv, random_state=self.seed)
        model = self.model_trainer.train_optimized_model(train_df, self.data_manager.item_metadata)
        self.recommendation_engine = RecommendationEngine(model, self.data_manager, self.max_candidates)
        return model, test_df

    def comprehensive_evaluation(self, model: HybridCollaborativeContentModel, test_df: pd.DataFrame) -> dict:
        predictions = model.predict_df(test_df)
        rmse = self.evaluator.calculate_rmse(predictions)
        ndcg = self.evaluator.calculate_ndcg_at_k(predictions, k=10)
        precision, recall = self.evaluator.calculate_precision_recall(predictions, k=10)
        metrics = {
            "rmse": round(rmse, 4),
            "ndcg_at_10": round(ndcg, 4),
            "precision_at_10": round(precision, 4),
            "recall_at_10": round(recall, 4),
        }
        print(f"RMSE: {rmse:.4f} | nDCG@10: {ndcg:.4f} | Precision@10: {precision:.4f} | Recall@10: {recall:.4f}")
        return metrics

    def demonstrate_system(self, user_id: str | None = None) -> list[tuple[str, float]]:
        uid = user_id or str(self.data_manager.train_df["user_id"].iloc[0])
        recs = self.recommendation_engine.get_recommendations(uid, n_recommendations=10)
        print(f"\nTop-10 Hybrid Recommendations for user {uid}:")
        for i, (item_id, score) in enumerate(recs, 1):
            meta = self.data_manager.get_item_metadata(item_id)
            print(f"  {i}. Item {item_id} (Score: {score:.3f}) - {', '.join(meta['genres'])} ({meta['release_year']})")
        return recs


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Collaborative + TF-IDF Content Movie Recommender")
    parser.add_argument("--synthetic", action="store_true", help="Use deterministic synthetic dataset.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-iter", type=int, default=6)
    parser.add_argument("--cv", type=int, default=3)
    args = parser.parse_args()

    coordinator = RecommendationSystemCoordinator(n_iter=args.n_iter, cv=args.cv, seed=args.seed)
    model, test_df = coordinator.setup_system(synthetic=args.synthetic)
    coordinator.comprehensive_evaluation(model, test_df)
    coordinator.demonstrate_system()


if __name__ == "__main__":
    main()
