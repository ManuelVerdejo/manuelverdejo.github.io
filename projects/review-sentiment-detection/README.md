# Review Sentiment Detection & Opinion Mining (ABSA)

Aspect-Based Sentiment Analysis (ABSA) and comparative opinion mining engine built with a **Voting Classifier** (`SVC` + `MultinomialNB`), **NLTK** semantic orientation features, and TF-IDF pipelines.

## Files
- [`review_sentiment_detector.py`](review_sentiment_detector.py) — Text preprocessing, semantic orientation scoring, and ensemble classification.
- [`Manual.pdf`](Manual.pdf) — Technical documentation.

## Quick Start
```bash
pip install numpy pandas scikit-learn nltk
python review_sentiment_detector.py
```
