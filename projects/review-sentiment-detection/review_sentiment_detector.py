r"""
Sistema Avanzado de Análisis de Sentimientos y Minería de Opiniones (ABSA)
=========================================================================
Combina VotingClassifier (SVC + MultinomialNB) sobre TF-IDF, manejo de negaciones
con reinicio por puntuación, orientación semántica consciente de negación y
detección comparativa basada en límites de palabra (\b...\b).
"""

import argparse
import math
import re
from sklearn.datasets import load_files
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tag import pos_tag
    from nltk.tokenize import sent_tokenize, word_tokenize
    NLTK_AVAILABLE = True
except Exception:
    nltk = None
    stopwords = None
    pos_tag = None
    sent_tokenize = None
    word_tokenize = None
    NLTK_AVAILABLE = False

DEFAULT_ENGLISH_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were", "will", "with",
})


def download_nltk_resources() -> None:
    """Lazy NLTK resource downloader (only invoked explicitly when requested)."""
    if not NLTK_AVAILABLE:
        return
    resources = {
        "stopwords": "corpora/stopwords",
        "movie_reviews": "corpora/movie_reviews",
        "punkt": "tokenizers/punkt",
        "punkt_tab": "tokenizers/punkt_tab",
        "averaged_perceptron_tagger": "taggers/averaged_perceptron_tagger",
        "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
    }
    for resource, path in resources.items():
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(resource, quiet=True)
            except Exception:
                continue


def _simple_sent_tokenize(text: str) -> list[str]:
    if NLTK_AVAILABLE and sent_tokenize is not None:
        try:
            return sent_tokenize(text)
        except LookupError:
            pass
    return [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]


def _simple_word_tokenize(text: str) -> list[str]:
    if NLTK_AVAILABLE and word_tokenize is not None:
        try:
            return word_tokenize(text)
        except LookupError:
            pass
    return re.findall(r"\w+|[.!?,]", text)


def _has_word_or_phrase(text_lower: str, pattern: str) -> bool:
    return re.search(r"\b" + re.escape(pattern.lower()) + r"\b", text_lower) is not None


class AspectBasedSentimentAnalyzer:
    """
    Implementa minería de opiniones basadas en aspectos (entidad, aspecto, orientación)
    con manejo de negaciones, orientación semántica y post-procesamiento comparativo.
    """

    def __init__(self):
        self.positive_seeds = [
            "excellent", "amazing", "great", "wonderful", "fantastic", "perfect",
            "outstanding", "brilliant", "superb", "magnificent", "exceptional",
            "finest", "top", "premium", "higher", "stronger", "enjoyable", "compelling",
        ]
        self.negative_seeds = [
            "poor", "terrible", "awful", "horrible", "bad", "worst",
            "dreadful", "appalling", "disappointing", "mediocre", "subpar",
            "weaker", "lower", "lesser", "reduced", "downgraded", "boring",
        ]
        self.comparative_positive_terms = {"better", "best", "superior", "improved", "enhanced", "upgraded"}
        self.comparative_negative_terms = {"worse", "worst", "inferior", "declined", "deteriorated"}

        self.comparative_keywords = [
            "better", "worse", "best", "worst", "superior", "inferior",
            "greater", "less", "more", "most", "least", "same", "similar",
            "different", "ahead", "exceed", "wins", "number one",
        ]
        self.negation_words = {
            "not", "never", "no", "none", "neither", "nothing",
            "nobody", "nowhere", "hardly", "scarcely", "barely",
        }
        self.comparative_sentiment_adjustments = {
            "better": 2,
            "best": 2,
            "superior": 2,
            "improved": 1,
            "enhanced": 1,
            "worse": -2,
            "worst": -2,
            "inferior": -2,
            "declined": -1,
            "deteriorated": -1,
        }

        if NLTK_AVAILABLE and stopwords is not None:
            try:
                self.stop_words = set(stopwords.words("english"))
            except LookupError:
                self.stop_words = set(DEFAULT_ENGLISH_STOPWORDS)
        else:
            self.stop_words = set(DEFAULT_ENGLISH_STOPWORDS)

    def preprocess_text(self, text) -> str:
        """Decode bytes cleanly (UTF-8) and normalize punctuation/whitespace."""
        if isinstance(text, (bytes, bytearray)):
            document = text.decode("utf-8", errors="replace")
        else:
            document = str(text)
        document = re.sub(r"[^a-zA-Z\s\.\!\?,]", " ", document)
        document = re.sub(r"\s+", " ", document)
        return document.lower().strip()

    def extract_aspects_and_opinions(self, text: str) -> list[tuple[str, str]]:
        sentences = _simple_sent_tokenize(text)
        aspects_opinions = []
        for sentence in sentences:
            tokens = _simple_word_tokenize(sentence.lower())
            if NLTK_AVAILABLE and pos_tag is not None:
                try:
                    pos_tags = pos_tag(tokens)
                except LookupError:
                    pos_tags = [(t, "NN") for t in tokens]
            else:
                pos_tags = [(t, "NN") for t in tokens]

            for i in range(len(pos_tags) - 1):
                w1, p1 = pos_tags[i]
                w2, p2 = pos_tags[i + 1]
                if p1.startswith("JJ") and p2.startswith("NN"):
                    aspects_opinions.append((f"{w1} {w2}", "aspect_opinion"))
                elif p1.startswith("RB") and p2.startswith("JJ"):
                    aspects_opinions.append((f"{w1} {w2}", "opinion_modifier"))
        return aspects_opinions

    def handle_negation(self, text: str) -> str:
        """Prefix negated tokens with NOT_ until punctuation resets negation scope."""
        words = _simple_word_tokenize(text.lower())
        negated_text = []
        negate = False
        for word in words:
            if word in self.negation_words:
                negate = True
                negated_text.append(word)
            elif word in {".", "!", "?", ","}:
                negate = False
                negated_text.append(word)
            elif negate:
                negated_text.append(f"NOT_{word}")
            else:
                negated_text.append(word)
        return " ".join(negated_text)

    def adjust_comparative_sentiment(self, text: str) -> str:
        """Boost non-negated comparative words using exact token matching (preserves NOT_*)."""
        tokens = text.split()
        out_tokens = []
        for tok in tokens:
            out_tokens.append(tok)
            if tok.startswith("NOT_") or tok.startswith("not_"):
                continue
            clean = tok.lower()
            weight = self.comparative_sentiment_adjustments.get(clean, 0)
            if weight > 0:
                out_tokens.extend([f"{clean}_positive"] * weight)
            elif weight < 0:
                out_tokens.extend([f"{clean}_negative"] * abs(weight))
        return " ".join(out_tokens)

    def preprocess_full(self, text) -> str:
        """Unified preprocessing pipeline applied identically at train and inference time."""
        clean = self.preprocess_text(text)
        negated = self.handle_negation(clean)
        return self.adjust_comparative_sentiment(negated)

    def calculate_semantic_orientation(self, phrase: str) -> float:
        """Compute negation-aware log2 semantic orientation using word-boundary tokens."""
        clean = self.preprocess_text(phrase)
        negated_tokens = self.handle_negation(clean).split()

        pos_score = 0.0
        neg_score = 0.0
        pos_set = set(self.positive_seeds) | self.comparative_positive_terms
        neg_set = set(self.negative_seeds) | self.comparative_negative_terms
        intensifiers = {"very", "extremely", "incredibly", "remarkably", "truly", "really"}

        boost = 1.0
        for tok in negated_tokens:
            if tok in intensifiers:
                boost = 1.5
                continue
            is_negated = tok.startswith("NOT_")
            base = tok[4:] if is_negated else tok
            if base in pos_set:
                if is_negated:
                    neg_score += 2.0 * boost
                else:
                    pos_score += 2.0 * boost
                boost = 1.0
            elif base in neg_set:
                if is_negated:
                    pos_score += 1.5 * boost
                else:
                    neg_score += 2.0 * boost
                boost = 1.0

        # Contextual comparative phrases (e.g. "better than", "worse than") on clean non-negated text
        for pat, w in (("better than", 2.0), ("superior to", 2.0), ("improved from", 1.5)):
            if _has_word_or_phrase(clean, pat) and not _has_word_or_phrase(clean, "not " + pat):
                pos_score += w
        for pat, w in (("worse than", 2.0), ("inferior to", 2.0), ("declined from", 1.5)):
            if _has_word_or_phrase(clean, pat) and not _has_word_or_phrase(clean, "not " + pat):
                neg_score += w

        positive_hits = max(pos_score * 100.0 + 0.01, 0.01)
        negative_hits = max(neg_score * 100.0 + 0.01, 0.01)
        return math.log2(positive_hits / negative_hits)

    def detect_comparative_sentences(self, text: str) -> list[dict]:
        sentences = _simple_sent_tokenize(text)
        comparative_sentences = []
        for sentence in sentences:
            sentence_lower = sentence.lower()
            for keyword in self.comparative_keywords:
                if _has_word_or_phrase(sentence_lower, keyword):
                    if any(_has_word_or_phrase(sentence_lower, w) for w in ("better", "worse", "superior", "inferior")):
                        comp_type = "Desigual"
                    elif any(_has_word_or_phrase(sentence_lower, w) for w in ("same", "similar", "equal")):
                        comp_type = "Equitativa"
                    elif any(_has_word_or_phrase(sentence_lower, w) for w in ("best", "worst", "most", "least")):
                        comp_type = "Superlativa"
                    else:
                        comp_type = "No gradual"
                    comparative_sentences.append({"sentence": sentence, "type": comp_type, "keyword": keyword})
                    break
        return comparative_sentences

    def apply_comparative_post_processing(
        self,
        text: str,
        initial_prediction: int,
        semantic_orientation: float,
        probabilities=None,
    ) -> int:
        """
        Post-process model predictions using initial_prediction as the primary anchor.
        Returns 0 (Negative), 1 (Positive), or 2 (Neutral).
        """
        text_lower = self.preprocess_text(text)
        neutral_patterns = [
            "similar to", "same as", "comparable", "equivalent", "equal",
            "neither good nor bad", "average", "okay", "nothing special",
            "similar", "like other", "typical",
        ]
        neutral_hits = sum(1 for p in neutral_patterns if _has_word_or_phrase(text_lower, p))

        # 1. Strong explicit neutral comparative cues + weak SO -> Neutral
        if neutral_hits > 0 and abs(semantic_orientation) <= 3.0:
            return 2

        # 2. Low-confidence model tie combined with near-zero semantic orientation -> Neutral
        if probabilities is not None and len(probabilities) >= 2:
            margin = abs(float(probabilities[1]) - float(probabilities[0]))
            if margin < 0.15 and abs(semantic_orientation) <= 2.0:
                return 2

        # 3. Weak semantic orientation with explicit "fine" / mixed signals -> Neutral
        if abs(semantic_orientation) <= 0.5 and _has_word_or_phrase(text_lower, "fine"):
            return 2

        # 4. Honor the trained VotingClassifier prediction by default
        return int(initial_prediction)


def create_advanced_pipeline(random_state: int = 42) -> Pipeline:
    """Create TF-IDF + soft-voting ensemble pipeline (SVC + MultinomialNB)."""
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=10000,
        min_df=1,
        max_df=0.95,
        sublinear_tf=True,
        token_pattern=r"(?u)\b[a-zA-Z_]{2,}\b",
    )
    svc = SVC(kernel="linear", C=2.0, probability=True, random_state=random_state)
    nb = MultinomialNB(alpha=0.5)
    ensemble = VotingClassifier(
        estimators=[("svc", svc), ("nb", nb)],
        voting="soft",
    )
    return Pipeline([("vectorizer", vectorizer), ("classifier", ensemble)])


def generate_synthetic_reviews(n_per_class: int = 40, seed: int = 42) -> tuple[list[str], list[int]]:
    """Deterministic offline synthetic movie review corpus for standalone execution/testing."""
    rng = __import__("random").Random(seed)
    pos_templates = [
        "The movie was excellent with amazing acting and superb cinematography.",
        "A brilliant and wonderful film, much better than the previous sequel.",
        "Outstanding direction, fantastic soundtrack, and truly compelling story.",
        "This film is superior to most releases this year and genuinely enjoyable.",
        "Magnificent performances and a great script made this an unforgettable movie.",
    ]
    neg_templates = [
        "The plot was terrible and awful with poor pacing and boring dialogue.",
        "Disappointing sequel, much worse than the original and inferior in every way.",
        "Horrible editing, dreadful acting, and one of the worst films I saw.",
        "A mediocre and subpar movie that was not interesting and not entertaining.",
        "Weak story, lower production quality, and a terrible ending.",
    ]
    X, y = [], []
    for _ in range(n_per_class):
        X.append(rng.choice(pos_templates))
        y.append(1)
        X.append(rng.choice(neg_templates))
        y.append(0)
    return X, y


def run_pipeline(synthetic: bool = False, max_samples: int | None = None, seed: int = 42) -> dict:
    analyzer = AspectBasedSentimentAnalyzer()

    source = "synthetic"
    if not synthetic and NLTK_AVAILABLE:
        try:
            movie_reviews = load_files(nltk.data.find("corpora/movie_reviews"), encoding="utf-8", decode_error="replace", random_state=seed)
            X_raw, y = list(movie_reviews.data), list(movie_reviews.target)
            source = "nltk_movie_reviews"
        except Exception:
            X_raw, y = generate_synthetic_reviews(n_per_class=60, seed=seed)
    else:
        X_raw, y = generate_synthetic_reviews(n_per_class=60, seed=seed)

    if max_samples is not None and max_samples > 0:
        X_raw = X_raw[:max_samples]
        y = y[:max_samples]

    processed_docs = [analyzer.preprocess_full(doc) for doc in X_raw]
    X_train, X_test, y_train, y_test = train_test_split(
        processed_docs, y, test_size=0.2, random_state=seed, stratify=y
    )

    pipeline = create_advanced_pipeline(random_state=seed)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))

    print(f"Dataset source: {source} ({len(processed_docs)} docs) | Test Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["Negativo", "Positivo"], zero_division=0))

    sample_reviews = [
        "The movie was excellent with great acting but poor sound quality",
        "This film is better than the previous one, with superior cinematography",
        "The plot was terrible and the worst I've ever seen",
        "It's similar to other films in the genre, nothing special",
        "The movie was okay, neither good nor bad",
    ]
    sample_outputs = []
    for review in sample_reviews:
        proc = analyzer.preprocess_full(review)
        init_pred = int(pipeline.predict([proc])[0])
        probs = pipeline.predict_proba([proc])[0]
        so = analyzer.calculate_semantic_orientation(review)
        final_pred = analyzer.apply_comparative_post_processing(review, init_pred, so, probabilities=probs)
        sample_outputs.append({
            "review": review,
            "initial_prediction": init_pred,
            "final_prediction": final_pred,
            "semantic_orientation": round(so, 3),
        })

    return {"source": source, "accuracy": acc, "samples": sample_outputs}


def main() -> None:
    parser = argparse.ArgumentParser(description="ABSA Sentiment Detector (VotingClassifier + Semantic Orientation)")
    parser.add_argument("--synthetic", action="store_true", help="Run on deterministic offline synthetic reviews.")
    parser.add_argument("--download-nltk", action="store_true", help="Download required NLTK corpora before running.")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.download_nltk:
        download_nltk_resources()
    run_pipeline(synthetic=args.synthetic, max_samples=args.max_samples, seed=args.seed)


if __name__ == "__main__":
    main()
