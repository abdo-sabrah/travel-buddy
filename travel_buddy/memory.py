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

The same store also keeps a small index of each user's chats under
(user_id, "chats"): thread_id -> title. The messages themselves stay in the
checkpointer; the index is only what the sidebar needs to list them.
"""
from .db import store

# store.search() returns only 10 items unless told otherwise.
MAX_PREFERENCES = 1000


def _namespace(user_id: str, kind: str) -> tuple[str, str]:
    # LangGraph doesn't allow "." in a namespace, but user ids may contain one.
    return (user_id.replace(".", "%2E"), kind)


def get_preferences(user_id: str) -> list[dict]:
    """Read every remembered travel preference for a user."""
    items = store.search(_namespace(user_id, "preferences"), limit=MAX_PREFERENCES)
    return [item.value for item in items]


def save_preference(user_id: str, preference: str, sentiment: str) -> None:
    """Write/overwrite a single preference, keyed by its name so
    re-stating a preference updates it instead of duplicating it."""
    store.put(
        _namespace(user_id, "preferences"),
        preference.strip().lower(),
        {"preference": preference.strip(), "sentiment": sentiment},
    )


def save_chat(user_id: str, thread_id: str, title: str) -> None:
    """Add a chat to the user's list, or mark it as just used."""
    store.put(_namespace(user_id, "chats"), thread_id, {"title": title})


def list_chats(user_id: str, limit: int = 20) -> list[dict]:
    """The user's most recently used chats, newest first."""
    items = store.search(_namespace(user_id, "chats"), limit=1000)
    items.sort(key=lambda item: item.updated_at, reverse=True)
    return [{"thread_id": item.key, "title": item.value["title"]} for item in items[:limit]]
