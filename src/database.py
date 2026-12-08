"""
database.py - everything that talks to the SQLite database.

Each function opens a short-lived connection, does its work, and closes it.
That keeps things simple and avoids sharing one connection between requests.

Every function takes a db_path argument so tests can use a temporary
database file instead of the real tickets.db.
"""

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from src import config


@contextmanager
def get_connection(db_path=config.DB_PATH):
    """Open a connection for a "with" block, then save (commit) and close it.

    Usage:
        with get_connection() as conn:
            conn.execute(...)

    row_factory lets us read columns by name, like a dict.
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn       # the code inside the "with" block runs here
        conn.commit()    # save changes if nothing went wrong
    finally:
        conn.close()     # always close, even if there was an error


def now_iso():
    """Current time as an ISO 8601 string, e.g. '2026-12-08T10:15:00+00:00'."""
    return datetime.now(timezone.utc).isoformat()


def create_table(db_path=config.DB_PATH):
    """Create the tickets table if it doesn't exist yet. Safe to call many times."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                predicted_category TEXT NOT NULL,
                confidence REAL NOT NULL,
                status TEXT NOT NULL,
                final_category TEXT,
                created_at TEXT NOT NULL,
                reviewed_at TEXT
            )
            """
        )


def insert_ticket(text, predicted_category, confidence, status, final_category,
                  db_path=config.DB_PATH):
    """Save a new ticket and return its full row as a dict."""
    with get_connection(db_path) as conn:
        # The ? placeholders let sqlite3 insert values safely.
        # Never build SQL by gluing strings together: that allows SQL injection.
        cursor = conn.execute(
            """
            INSERT INTO tickets
                (text, predicted_category, confidence, status, final_category, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (text, predicted_category, confidence, status, final_category, now_iso()),
        )
        new_id = cursor.lastrowid
    return get_ticket(new_id, db_path)


def get_ticket(ticket_id, db_path=config.DB_PATH):
    """Return one ticket as a dict, or None if it doesn't exist."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
    return dict(row) if row else None


def list_tickets(status=None, db_path=config.DB_PATH):
    """Return all tickets, or only those with the given status, oldest first."""
    with get_connection(db_path) as conn:
        if status is None:
            rows = conn.execute("SELECT * FROM tickets ORDER BY id").fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM tickets WHERE status = ? ORDER BY id", (status,)
            ).fetchall()
    return [dict(row) for row in rows]


def review_ticket(ticket_id, category, db_path=config.DB_PATH):
    """Apply a reviewer's decision: set the final category, mark routed, stamp the time.

    Returns the updated ticket, or None if the ticket doesn't exist.
    """
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE tickets
            SET final_category = ?, status = ?, reviewed_at = ?
            WHERE id = ?
            """,
            (category, config.STATUS_ROUTED, now_iso(), ticket_id),
        )
        if cursor.rowcount == 0:  # no row matched that id
            return None
    return get_ticket(ticket_id, db_path)


def get_metrics(db_path=config.DB_PATH):
    """Count tickets and work out the review and correction rates."""
    with get_connection(db_path) as conn:
        total = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]

        # Start every count at 0 so categories/statuses with no tickets still appear.
        by_status = {config.STATUS_ROUTED: 0, config.STATUS_NEEDS_REVIEW: 0}
        for row in conn.execute("SELECT status, COUNT(*) AS n FROM tickets GROUP BY status"):
            by_status[row["status"]] = row["n"]

        # by_category counts the final category, i.e. where the ticket actually went.
        # Tickets still waiting for review have no final category, so they aren't counted.
        by_category = {category: 0 for category in config.CATEGORIES}
        for row in conn.execute(
            "SELECT final_category, COUNT(*) AS n FROM tickets "
            "WHERE final_category IS NOT NULL GROUP BY final_category"
        ):
            by_category[row["final_category"]] = row["n"]

        # A ticket was "sent to review" if a reviewer has handled it
        # (reviewed_at is set) or it is still waiting (status needs_review).
        sent_to_review = conn.execute(
            "SELECT COUNT(*) FROM tickets WHERE reviewed_at IS NOT NULL OR status = ?",
            (config.STATUS_NEEDS_REVIEW,),
        ).fetchone()[0]

        reviewed = conn.execute(
            "SELECT COUNT(*) FROM tickets WHERE reviewed_at IS NOT NULL"
        ).fetchone()[0]
        corrected = conn.execute(
            "SELECT COUNT(*) FROM tickets "
            "WHERE reviewed_at IS NOT NULL AND final_category != predicted_category"
        ).fetchone()[0]

    # Guard against dividing by zero when there are no tickets yet.
    review_rate = sent_to_review / total if total else 0.0
    correction_rate = corrected / reviewed if reviewed else 0.0

    return {
        "total_tickets": total,
        "by_status": by_status,
        "by_category": by_category,
        "review_rate": round(review_rate, 2),
        "correction_rate": round(correction_rate, 2),
    }
