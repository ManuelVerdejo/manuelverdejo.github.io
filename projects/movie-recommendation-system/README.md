# Hybrid Movie Recommendation System

Hybrid recommender combining collaborative filtering (**TruncatedSVD** latent factorization + **item-KNN cosine similarity**) with content-based filtering (**Scikit-learn TF-IDF & cosine similarity**), leak-free cross-validated hyperparameter tuning, diversity-aware re-ranking, and dedicated Cold-Start mitigation.

## Files
- [`movie_recommendation.py`](movie_recommendation.py) — Data manager, hybrid CF + TF-IDF engine, ranking evaluator (`RMSE`, `nDCG@10`, `Precision@10`, `Recall@10`), and CLI.
- [`tests/test_movie_recommendation.py`](tests/test_movie_recommendation.py) — Automated `pytest` suite covering unseen-item filtering, determinism, cold-start fallbacks, diversity backfill, and ranking metrics.
- [`Manual.pdf`](Manual.pdf) — Technical documentation.

## Quick Start
```bash
pip install -r requirements.txt
python movie_recommendation.py --synthetic
pytest tests/ -v
```
