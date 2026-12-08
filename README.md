# Smart Support Ticket Router

A small Python service that reads support tickets, predicts their category
(**Billing**, **Technical**, **Access** or **Other**) and routes them.
If the model is not confident enough, the ticket goes to a human review queue.
Reviewers' corrections are saved, so we can measure how often the model is wrong.

> **Sample data only.** `data/tickets.csv` contains 180 hand-written example
> tickets (45 per category). It is not a real support dataset, so the accuracy
> numbers only show that the pipeline works, not how it would perform in production.

## How it works

1. **Train** (`src/train.py`): TF-IDF turns ticket text into numbers, and
   Logistic Regression learns which words point to which category.
   The data is split 80/20 (stratified, `random_state=42`), the script prints
   accuracy and a per-category report, and saves the model to `model/model.joblib`.
2. **Classify** (`src/classifier.py`): confidence is the highest probability
   from `predict_proba`. At or above **0.70** the ticket is `routed`;
   below it, the ticket is `needs_review`. The threshold lives in `src/config.py`.
3. **Store** (`src/database.py`): tickets are saved in SQLite (`tickets.db`).
4. **Serve** (`src/main.py`): a FastAPI app with four endpoints. The model is
   loaded once at startup, not on every request.

## Project structure

```
ticket-router/
├── data/tickets.csv        sample training data
├── model/                  model.joblib is saved here by train.py
├── src/
│   ├── config.py           threshold, categories, file paths
│   ├── train.py            training + evaluation
│   ├── classifier.py       load model, predict category and confidence
│   ├── database.py         create table, insert, query, update, metrics
│   └── main.py             FastAPI app and endpoints
├── tests/
│   ├── test_classifier.py
│   ├── test_database.py
│   └── test_api.py
├── pytest.ini              lets pytest import the src package
├── requirements.txt
└── README.md
```

## Setup

You need Python 3.10 or newer (built for 3.11+, tested on 3.10 and 3.13). From the project folder:

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

## Train the model

```bash
python src/train.py
```

This prints accuracy and a precision/recall report, then saves `model/model.joblib`.

## Run the API

```bash
uvicorn src.main:app --reload
```

Open <http://127.0.0.1:8000/docs> to try every endpoint in the browser.

| Method | Path | What it does |
|---|---|---|
| POST | `/tickets` | Classify and store a ticket. Body: `{"text": "..."}` (10 to 2000 characters) |
| GET | `/tickets?status=needs_review` | List tickets, optionally filtered by `routed` or `needs_review` |
| POST | `/tickets/{id}/review` | Reviewer sets the correct category. Body: `{"category": "Technical"}` |
| GET | `/metrics` | Counts by status and category, plus review and correction rates |

**Metrics definitions**
- `review_rate`: share of all tickets that were sent to review (still waiting or already reviewed).
- `correction_rate`: share of reviewed tickets where the reviewer chose a different category than the model.
- `by_category` counts each ticket's final category, so tickets still waiting for review are not counted there.

## Run the tests

Train the model first (the API tests use it), then:

```bash
pytest
```

The tests use temporary databases, so your `tickets.db` is never changed.

## Limitations

- The data is small and hand-written, so the model is easily fooled by wording it hasn't seen.
- `LogisticRegression` uses `C=10` (less regularisation than the default). With the default,
  almost no ticket reached 0.70 confidence on this small dataset.
- Reviewer corrections are stored but not used to retrain the model (out of scope).
