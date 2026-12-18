"""Automated pytest suite for Hybrid Movie Recommendation System."""

import math
import sys
from pathlib import Path

PROJ_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))

from movie_recommendation import (  # noqa: E402
    AdvancedEvaluator,
    DataManager,
    HybridCollaborativeContentModel,
    RecommendationEngine,
    RecommendationSystemCoordinator,
    generate_synthetic_ratings,
)


def test_excludes_already_rated_items_and_deterministic():
    c1 = RecommendationSystemCoordinator(n_iter=2, cv=2, seed=42)
    m1, _ = c1.setup_system(synthetic=True)
    uid = str(c1.data_manager.train_df["user_id"].iloc[0])
    recs1 = c1.recommendation_engine.get_recommendations(uid, n_recommendations=10)

    c2 = RecommendationSystemCoordinator(n_iter=2, cv=2, seed=42)
    c2.setup_system(synthetic=True)
    recs2 = c2.recommendation_engine.get_recommendations(uid, n_recommendations=10)

    assert recs1 == recs2
    assert len(recs1) == 10
    rated = c1.data_manager.user_rated_items[uid]
    assert all(iid not in rated for iid, _ in recs1)


def test_cold_start_and_diversity_backfill():
    ratings, meta = generate_synthetic_ratings(n_users=25, n_items=20, n_ratings=200, seed=7)
    dm = DataManager(test_size=0.2, random_state=7)
    train_df, _ = dm.load_data(ratings_df=ratings, item_metadata=meta)
    model = HybridCollaborativeContentModel(n_factors=5, random_state=7).fit(train_df, dm.item_metadata)
    engine = RecommendationEngine(model, dm)

    # Unknown cold-start user still gets 8 popular recommendations
    cold_recs = engine.get_recommendations("unknown_user_999", n_recommendations=8)
    assert len(cold_recs) == 8

    # Tight diversity threshold (0.0) still backfills to exact n_recommendations
    uid = str(train_df["user_id"].iloc[0])
    diverse_recs = engine.get_recommendations(uid, n_recommendations=6, diversity_threshold=0.0)
    assert len(diverse_recs) == 6
    assert len({iid for iid, _ in diverse_recs}) == 6


def test_ranking_metrics_edge_cases():
    # User with < k (only 2) test items and threshold filtering
    preds = [
        ("u1", "i1", 5.0, 4.9),
        ("u1", "i2", 2.0, 3.0),
    ]
    ndcg = AdvancedEvaluator.calculate_ndcg_at_k(preds, k=10, threshold=3.5)
    assert math.isclose(ndcg, 1.0, rel_tol=1e-9)

    prec, rec = AdvancedEvaluator.calculate_precision_recall(preds, k=10, threshold=3.5)
    # 1 relevant out of 2 items -> Precision = 1/2 = 0.5 (not 1/10!), Recall = 1/1 = 1.0
    assert math.isclose(prec, 0.5, rel_tol=1e-9)
    assert math.isclose(rec, 1.0, rel_tol=1e-9)

    # Zero-relevant edge case returns 0.0 instead of NaN
    no_rel = [("u2", "i3", 1.0, 4.0)]
    p0, r0 = AdvancedEvaluator.calculate_precision_recall(no_rel, k=5, threshold=3.5)
    assert p0 == 0.0 and r0 == 0.0
