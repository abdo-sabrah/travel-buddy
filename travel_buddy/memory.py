"""
CONCEPT: Long-term memory
-------------------------
The store (a `PostgresStore`, created in db.py) is LangGraph's key/value
store for facts that should survive PAST a single conversation and be shared
ACROSS threads — the opposite of the checkpointer (short-term memory), which
is scoped to one thread_id.

Data is organized as: namespace (a tuple, like a folder path) -> key -> value.
Here we namespace by (user_id, "preferences") so "alice" and "bob" each get
their own isolated set of travel preferences. Because they are rows in
Postgres, they are still there after a new conversation (new thread_id) or a
full restart of the app.
"""
from .db import store

# store.search() returns only 10 items unless told otherwise.
MAX_PREFERENCES = 1000


def get_preferences(user_id: str) -> list[dict]:
    """Read every remembered travel preference for a user."""
    items = store.search((user_id, "preferences"), limit=MAX_PREFERENCES)
    return [item.value for item in items]


def save_preference(user_id: str, preference: str, sentiment: str) -> None:
    """Write/overwrite a single preference, keyed by its name so
    re-stating a preference updates it instead of duplicating it."""
    store.put(
        (user_id, "preferences"),
        preference.strip().lower(),
        {"preference": preference.strip(), "sentiment": sentiment},
    )
