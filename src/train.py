"""
train.py - trains the ticket classifier and saves it to model/model.joblib.

Run from the project root:
    python src/train.py

Steps:
  1. Load the labelled tickets from data/tickets.csv
  2. Split them 80/20 into training and test sets (stratified)
  3. Train a Pipeline: TF-IDF (text -> numbers) + Logistic Regression
  4. Print accuracy and a per-category precision/recall report
  5. Save the trained pipeline to disk
"""

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# When you run "python src/train.py", Python adds src/ to its search path,
# so we can import config directly.
import config


def load_data(path=config.DATA_PATH):
    """Read the CSV and return two lists: ticket texts and their categories."""
    df = pd.read_csv(path)
    return df["text"].tolist(), df["category"].tolist()


def build_pipeline():
    """Create the (untrained) model: TF-IDF features + Logistic Regression.

    A Pipeline chains steps so that training and predicting always
    apply the same text processing. We save the whole pipeline, so the
    API gets the vectorizer and the classifier in one object.
    """
    return Pipeline([
        # TF-IDF turns each ticket into a vector of word weights.
        # Common words like "the" or "is" are removed (stop_words).
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english")),
        # Logistic Regression learns which words point to which category.
        # C=10 means "trust the training data more" (less regularisation).
        # With the default C=1 and a small dataset, the model is too
        # unsure of itself and almost every ticket would fall below 0.70.
        ("clf", LogisticRegression(C=10, max_iter=1000)),
    ])


def main():
    texts, labels = load_data()
    print(f"Loaded {len(texts)} tickets from {config.DATA_PATH}")

    # stratify=labels keeps the same category mix in both sets.
    # random_state fixes the shuffle so results are repeatable.
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=config.TEST_SIZE,
        stratify=labels,
        random_state=config.RANDOM_STATE,
    )
    print(f"Training on {len(X_train)} tickets, testing on {len(X_test)}\n")

    model = build_pipeline()
    model.fit(X_train, y_train)

    # Evaluate on the test set, which the model has never seen.
    predictions = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, predictions):.2f}\n")
    print("Per-category report:")
    print(classification_report(y_test, predictions, labels=config.CATEGORIES, zero_division=0))

    # Save the trained pipeline. The API loads this file at startup.
    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.MODEL_PATH)
    print(f"Model saved to {config.MODEL_PATH}")


# This block only runs when the file is executed directly,
# not when another file imports it.
if __name__ == "__main__":
    main()
