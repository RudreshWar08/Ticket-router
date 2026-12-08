"""Tests for the API endpoints in src/main.py.

These use the real trained model, so run 'python src/train.py' first.
Each test uses its own temporary database, so tickets.db is never touched.
"""

import pytest
from fastapi.testclient import TestClient

from src import main


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Point the app at a temporary database for this test.
    monkeypatch.setattr(main, "DB_PATH", tmp_path / "test.db")
    # "with" runs the app's startup code (load model, create table).
    with TestClient(main.app) as test_client:
        yield test_client


def add_ticket(client, text):
    """Helper: post a ticket and return the JSON response."""
    response = client.post("/tickets", json={"text": text})
    assert response.status_code == 201
    return response.json()


def test_clear_ticket_is_routed(client):
    body = add_ticket(client, "I was charged twice this month.")
    assert body["predicted_category"] == "Billing"
    assert body["status"] == "routed"
    assert body["final_category"] == "Billing"
    assert body["id"] == 1


def test_vague_ticket_needs_review(client):
    body = add_ticket(client, "Hello, I have a question")
    assert body["status"] == "needs_review"
    assert body["final_category"] is None


@pytest.mark.parametrize("text", ["too short", "x" * 2001])
def test_text_length_is_validated(client, text):
    response = client.post("/tickets", json={"text": text})
    assert response.status_code == 422


def test_list_tickets_with_and_without_filter(client):
    add_ticket(client, "I was charged twice this month.")
    add_ticket(client, "Hello, I have a question")
    assert len(client.get("/tickets").json()) == 2
    queue = client.get("/tickets", params={"status": "needs_review"}).json()
    assert len(queue) == 1
    assert queue[0]["text"] == "Hello, I have a question"


def test_list_tickets_rejects_unknown_status(client):
    response = client.get("/tickets", params={"status": "closed"})
    assert response.status_code == 422


def test_review_sets_category_and_routes(client):
    ticket = add_ticket(client, "Hello, I have a question")
    response = client.post(f"/tickets/{ticket['id']}/review", json={"category": "Technical"})
    assert response.status_code == 200
    body = response.json()
    assert body["final_category"] == "Technical"
    assert body["status"] == "routed"
    assert body["reviewed_at"] is not None


def test_review_missing_ticket_returns_404(client):
    response = client.post("/tickets/999/review", json={"category": "Billing"})
    assert response.status_code == 404


def test_review_rejects_invalid_category(client):
    ticket = add_ticket(client, "Hello, I have a question")
    response = client.post(f"/tickets/{ticket['id']}/review", json={"category": "Sales"})
    assert response.status_code == 422


def test_metrics_reflect_a_correction(client):
    add_ticket(client, "I was charged twice this month.")      # routed as Billing
    vague = add_ticket(client, "Hello, I have a question")      # needs review
    client.post(f"/tickets/{vague['id']}/review", json={"category": "Technical"})

    metrics = client.get("/metrics").json()
    assert metrics["total_tickets"] == 2
    assert metrics["by_status"] == {"routed": 2, "needs_review": 0}
    assert metrics["by_category"]["Billing"] == 1
    assert metrics["by_category"]["Technical"] == 1
    assert metrics["review_rate"] == 0.5
    # The model guessed Other (not Technical), so this counts as a correction.
    assert metrics["correction_rate"] == 1.0
