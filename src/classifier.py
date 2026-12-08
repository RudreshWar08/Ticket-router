"""
classifier.py - loads the trained model and turns a ticket into a prediction.

The API calls load_model() once at startup, then classify() for each ticket.
"""

import joblib

from src import config


def load_model(path=config.MODEL_PATH):
    """Load the saved Pipeline from disk.

    Raises a clear error if the model hasn't been trained yet.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"No model found at {path}. Run 'python src/train.py' first."
        )
    return joblib.load(path)


def predict(model, text):
    """Return (category, confidence) for one ticket.

    predict_proba gives one probability per category, e.g.
    [0.05, 0.85, 0.06, 0.04]. The confidence is the highest of these,
    and the category is the one that probability belongs to.
    """
    probabilities = model.predict_proba([text])[0]  # [0] = our single ticket
    best_index = probabilities.argmax()             # position of the highest value
    category = str(model.classes_[best_index])
    confidence = float(probabilities[best_index])
    return category, confidence


def decide_status(confidence, threshold=config.CONFIDENCE_THRESHOLD):
    """Route the ticket if the model is confident enough, otherwise send it to review."""
    if confidence >= threshold:
        return config.STATUS_ROUTED
    return config.STATUS_NEEDS_REVIEW


def classify(model, text):
    """Predict a ticket and decide its routing in one step.

    Returns a dict with everything the API needs to store the ticket.
    final_category is filled in only when the ticket is routed;
    for tickets that need review it stays None until a reviewer decides.
    """
    category, confidence = predict(model, text)
    status = decide_status(confidence)
    final_category = category if status == config.STATUS_ROUTED else None
    return {
        "predicted_category": category,
        "confidence": confidence,
        "status": status,
        "final_category": final_category,
    }
