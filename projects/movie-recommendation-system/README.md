# Hybrid Movie Recommendation System

Hybrid recommender combining collaborative filtering (**Surprise SVD & KNN**) with content-based similarity (**Scikit-learn TF-IDF & cosine similarity**), hyperparameter tuning via `RandomizedSearchCV`, and dedicated Cold-Start mitigation.

## Files
- [`movie_recommendation.py`](movie_recommendation.py) — Data manager, collaborative/content engines, and evaluation pipeline.
- [`Manual.pdf`](Manual.pdf) — Technical documentation.

## Quick Start
```bash
pip install pandas numpy scipy scikit-learn scikit-surprise
python movie_recommendation.py
```
