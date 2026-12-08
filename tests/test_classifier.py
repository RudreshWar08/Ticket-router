"""Tests for src/classifier.py.

We train a tiny model right here in the test, so these tests don't depend
on model/model.joblib and run in under a second.
"""

import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src import classifier, config


@pytest.fixture
def tiny_model():
    """A small model trained on a handful of obvious examples."""
    texts = [
        "charged twice refund invoice payment",
        "refund my payment invoice charge",
        "app crashes error bug server",
        "error crash bug app freezes",
        "password login locked account",
        "cannot login password reset",
        "job openings office hours feedback",
        "feedback office hours careers",
    ]
    labels = ["Billing", "Billing", "Technical", "Technical",
              "Access", "Access", "Other", "Other"]
    model = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english")),
        ("clf", LogisticRegression(C=10, max_iter=1000)),
    ])
    model.fit(texts, labels)
    return model


def test_predict_returns_valid_category_and_confidence(tiny_model):
    category, confidence = classifier.predict(tiny_model, "I need a refund for my payment")
    assert category in config.CATEGORIES
    assert 0.0 <= confidence <= 1.0


def test_predict_picks_the_obvious_category(tiny_model):
    category, _ = classifier.predict(tiny_model, "the app crashes with an error")
    assert category == "Technical"


def test_decide_status_at_and_around_threshold():
    # Exactly at the threshold counts as confident (>=).
    assert classifier.decide_status(0.70) == "routed"
    assert classifier.decide_status(0.95) == "routed"
    assert classifier.decide_status(0.69) == "needs_review"


def test_decide_status_uses_custom_threshold():
    assert classifier.decide_status(0.6, threshold=0.5) == "routed"


def test_classify_routed_ticket_sets_final_category(tiny_model, monkeypatch):
    # Force a high confidence so we know the ticket is routed.
    monkeypatch.setattr(classifier, "predict", lambda model, text: ("Billing", 0.9))
    result = classifier.classify(tiny_model, "any text")
    assert result["status"] == "routed"
    assert result["final_category"] == "Billing"


def test_classify_low_confidence_leaves_final_category_empty(tiny_model, monkeypatch):
    monkeypatch.setattr(classifier, "predict", lambda model, text: ("Other", 0.4))
    result = classifier.classify(tiny_model, "any text")
    assert result["status"] == "needs_review"
    assert result["final_category"] is None


def test_load_model_missing_file_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.py"):
        classifier.load_model(tmp_path / "missing.joblib")
