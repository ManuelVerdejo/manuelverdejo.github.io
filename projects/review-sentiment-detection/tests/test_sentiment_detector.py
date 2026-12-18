"""Automated pytest suite for Review Sentiment Detection (zero network calls)."""

import sys
from pathlib import Path

PROJ_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))

from review_sentiment_detector import (  # noqa: E402
    AspectBasedSentimentAnalyzer,
    create_advanced_pipeline,
    generate_synthetic_reviews,
    run_pipeline,
)


def test_preprocess_bytes_and_str_no_corruption():
    analyzer = AspectBasedSentimentAnalyzer()
    raw_bytes = b"Great acting!\nPoor sound quality.\n"
    cleaned = analyzer.preprocess_text(raw_bytes)
    assert not cleaned.startswith("b ")
    assert "ngreat" not in cleaned and "npoor" not in cleaned
    assert "great acting" in cleaned and "poor sound quality" in cleaned


def test_word_boundary_and_negation_safety():
    analyzer = AspectBasedSentimentAnalyzer()
    # "stop" must not trigger positive seed "top"; "forbad" must not trigger "bad"
    so_neutral = analyzer.calculate_semantic_orientation("Please stop and do not forbad the sequence.")
    assert so_neutral == 0.0

    # Negated comparative "not better" must emit NOT_better and never better_positive
    full = analyzer.preprocess_full("The sequel is not better. Actually, the ending was great!")
    assert "NOT_better" in full
    assert "better_positive" not in full
    # Punctuation resets negation before "great"
    assert "NOT_great" not in full

    # Non-negated "not excellent" must produce negative semantic orientation
    assert analyzer.calculate_semantic_orientation("The movie was not excellent") < 0.0


def test_post_processing_honors_initial_prediction():
    analyzer = AspectBasedSentimentAnalyzer()
    # Clear positive model prediction without neutral cues stays 1 even if SO is 0
    assert analyzer.apply_comparative_post_processing("Strong movie overall", 1, 0.0, probabilities=[0.1, 0.9]) == 1
    assert analyzer.apply_comparative_post_processing("Weak movie overall", 0, 0.0, probabilities=[0.9, 0.1]) == 0
    # Explicit neutral comparative phrase shifts to 2 (Neutral)
    assert analyzer.apply_comparative_post_processing("It is similar to other films", 1, 0.0, probabilities=[0.4, 0.6]) == 2


def test_voting_classifier_pipeline_smoke():
    X, y = generate_synthetic_reviews(n_per_class=20, seed=42)
    analyzer = AspectBasedSentimentAnalyzer()
    X_proc = [analyzer.preprocess_full(t) for t in X]
    pipe = create_advanced_pipeline(random_state=42)
    pipe.fit(X_proc, y)
    preds = pipe.predict(X_proc[:6])
    assert len(preds) == 6
    assert set(preds).issubset({0, 1})

    res = run_pipeline(synthetic=True, seed=42)
    assert res["accuracy"] >= 0.8
