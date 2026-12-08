"""
config.py - all settings for the ticket router live here.

Keeping settings in one place means we can change something
(like the confidence threshold) without hunting through every file.
"""

from pathlib import Path

# ---- File paths -------------------------------------------------------------
# __file__ is this file (src/config.py). .parent is the src/ folder,
# and .parent again is the project root (ticket-router/).
# Building paths from the project root means the code works no matter
# which folder you run it from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "tickets.csv"      # training data
MODEL_PATH = PROJECT_ROOT / "model" / "model.joblib"   # saved trained model
DB_PATH = PROJECT_ROOT / "tickets.db"                  # SQLite database file

# ---- Categories ---------------------------------------------------------------
# The only four categories a ticket can have. Spelling matters:
# the API will reject anything that isn't in this list.
CATEGORIES = ["Billing", "Technical", "Access", "Other"]

# ---- Routing ------------------------------------------------------------------
# If the model's confidence is at or above this value, the ticket is
# routed automatically. Below it, a human reviews the ticket.
CONFIDENCE_THRESHOLD = 0.70

# The two possible ticket statuses.
STATUS_ROUTED = "routed"
STATUS_NEEDS_REVIEW = "needs_review"

# ---- Training -----------------------------------------------------------------
TEST_SIZE = 0.2       # 20% of the data is held back for testing
RANDOM_STATE = 42     # fixed seed so results are the same every run
