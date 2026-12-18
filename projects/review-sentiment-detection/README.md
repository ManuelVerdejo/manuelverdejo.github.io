# Review Sentiment Detection & Opinion Mining (ABSA)

Aspect-Based Sentiment Analysis (ABSA) and comparative opinion mining engine built with a soft-voting **VotingClassifier** (`SVC` + `MultinomialNB`), word-boundary semantic orientation scoring, punctuation-scoped negation handling, and unified TF-IDF pipelines.

## Files
- [`review_sentiment_detector.py`](review_sentiment_detector.py) — UTF-8 text preprocessing, negation & comparative handling, `VotingClassifier` pipeline, and CLI with offline synthetic fallback.
- [`tests/test_sentiment_detector.py`](tests/test_sentiment_detector.py) — Zero-network `pytest` suite verifying byte decoding, word-boundary matching, negation rules, post-processing, and ensemble training.
- [`Manual.pdf`](Manual.pdf) — Technical documentation.

## Quick Start
```bash
pip install -r requirements.txt
python review_sentiment_detector.py --synthetic
pytest tests/ -v
```
