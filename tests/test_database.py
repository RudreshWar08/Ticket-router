"""Tests for src/database.py. Each test gets its own empty temporary database."""

import pytest

from src import database


@pytest.fixture
def db(tmp_path):
    """Create a fresh database file in a temp folder pytest cleans up for us."""
    path = tmp_path / "test.db"
    database.create_table(path)
    return path


def test_insert_and_get_ticket(db):
    saved = database.insert_ticket("I was charged twice", "Billing", 0.9, "routed", "Billing", db_path=db)
    assert saved["id"] == 1
    assert saved["created_at"]          # timestamp was filled in
    assert saved["reviewed_at"] is None
    assert database.get_ticket(1, db_path=db)["text"] == "I was charged twice"


def test_get_missing_ticket_returns_none(db):
    assert database.get_ticket(999, db_path=db) is None


def test_list_tickets_filters_by_status(db):
    database.insert_ticket("clear ticket text", "Billing", 0.9, "routed", "Billing", db_path=db)
    database.insert_ticket("vague ticket text", "Other", 0.4, "needs_review", None, db_path=db)
    assert len(database.list_tickets(db_path=db)) == 2
    review_queue = database.list_tickets("needs_review", db_path=db)
    assert [t["text"] for t in review_queue] == ["vague ticket text"]


def test_review_ticket_updates_fields(db):
    database.insert_ticket("vague ticket text", "Other", 0.4, "needs_review", None, db_path=db)
    updated = database.review_ticket(1, "Technical", db_path=db)
    assert updated["final_category"] == "Technical"
    assert updated["status"] == "routed"
    assert updated["reviewed_at"] is not None


def test_review_missing_ticket_returns_none(db):
    assert database.review_ticket(999, "Billing", db_path=db) is None


def test_metrics_on_empty_database(db):
    metrics = database.get_metrics(db_path=db)
    assert metrics["total_tickets"] == 0
    assert metrics["review_rate"] == 0.0
    assert metrics["correction_rate"] == 0.0


def test_metrics_counts_and_rates(db):
    database.insert_ticket("routed ticket", "Billing", 0.9, "routed", "Billing", db_path=db)
    database.insert_ticket("vague one", "Other", 0.4, "needs_review", None, db_path=db)
    database.insert_ticket("vague two", "Access", 0.5, "needs_review", None, db_path=db)
    database.review_ticket(2, "Technical", db_path=db)  # reviewer corrects Other -> Technical
    database.review_ticket(3, "Access", db_path=db)     # reviewer agrees with the model

    metrics = database.get_metrics(db_path=db)
    assert metrics["total_tickets"] == 3
    assert metrics["by_status"] == {"routed": 3, "needs_review": 0}
    assert metrics["by_category"] == {"Billing": 1, "Technical": 1, "Access": 1, "Other": 0}
    assert metrics["review_rate"] == 0.67      # 2 of 3 went to review
    assert metrics["correction_rate"] == 0.5   # 1 of 2 reviews changed the category
