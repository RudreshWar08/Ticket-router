"""
main.py - the FastAPI app.

Run from the project root:
    uvicorn src.main:app --reload
Then open http://127.0.0.1:8000/docs to try every endpoint in the browser.
"""

from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src import classifier, config, database

# The database file the API uses. Tests replace this with a temporary file.
DB_PATH = config.DB_PATH

# The trained model. It is loaded once at startup (see lifespan below),
# not on every request, because loading from disk is slow.
model = None


@asynccontextmanager
async def lifespan(app):
    """Code before 'yield' runs once when the server starts."""
    global model
    model = classifier.load_model()
    database.create_table(DB_PATH)
    yield  # the server handles requests while we're paused here


app = FastAPI(title="Smart Support Ticket Router", lifespan=lifespan)


# ---- Request and response shapes (Pydantic models) ------------------------------
# FastAPI uses these to validate input automatically. If a request doesn't
# match, FastAPI returns a 422 error before our code even runs.

# Literal[...] means "only these exact values are allowed".
# We build them from config so the allowed values are defined in one place.
Category = Literal[tuple(config.CATEGORIES)]
Status = Literal[config.STATUS_ROUTED, config.STATUS_NEEDS_REVIEW]


class TicketIn(BaseModel):
    text: str = Field(min_length=10, max_length=2000)


class ReviewIn(BaseModel):
    category: Category


class TicketOut(BaseModel):
    id: int
    predicted_category: str
    confidence: float
    status: str
    final_category: Optional[str]


class TicketDetail(TicketOut):
    """The full ticket, used when listing tickets."""
    text: str
    created_at: str
    reviewed_at: Optional[str]


# ---- Endpoints ---------------------------------------------------------------------

@app.post("/tickets", response_model=TicketOut, status_code=201)
def create_ticket(ticket: TicketIn):
    """Classify a new ticket, save it, and return the routing decision."""
    result = classifier.classify(model, ticket.text)
    saved = database.insert_ticket(
        text=ticket.text,
        predicted_category=result["predicted_category"],
        confidence=result["confidence"],
        status=result["status"],
        final_category=result["final_category"],
        db_path=DB_PATH,
    )
    # Round for a tidy response; the database keeps the full value.
    saved["confidence"] = round(saved["confidence"], 2)
    return saved


@app.get("/tickets", response_model=list[TicketDetail])
def get_tickets(status: Optional[Status] = None):
    """List tickets. Use ?status=needs_review to see the review queue.

    Because status is typed as Status, any other value gets a 422 automatically.
    """
    return database.list_tickets(status, db_path=DB_PATH)


@app.post("/tickets/{ticket_id}/review", response_model=TicketDetail)
def review_ticket(ticket_id: int, review: ReviewIn):
    """A reviewer sets the correct category. The ticket becomes routed."""
    updated = database.review_ticket(ticket_id, review.category, db_path=DB_PATH)
    if updated is None:
        raise HTTPException(status_code=404, detail="Ticket not found")
    return updated


@app.get("/metrics")
def get_metrics():
    """Simple counts plus review and correction rates."""
    return database.get_metrics(db_path=DB_PATH)
