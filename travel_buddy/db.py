"""
CONCEPT: Persistence in PostgreSQL
----------------------------------
Both kinds of memory live in one Postgres database, set by DATABASE_URL:

- `checkpointer` (PostgresSaver) -> short-term memory, per thread_id
- `store`        (PostgresStore) -> long-term memory, per user_id

They share one connection pool, because Streamlit serves each browser
session from its own thread. `setup()` creates LangGraph's tables the first
time and does nothing on later runs, so there is no separate migration step.
"""
import os

from dotenv import load_dotenv
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool, PoolTimeout

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError(
        "DATABASE_URL is not set.\n"
        "Copy .env.example to .env and fill in your PostgreSQL connection string, e.g.\n"
        "postgresql://postgres:yourpassword@localhost:5432/travel_buddy"
    )

pool = ConnectionPool(
    DATABASE_URL,
    min_size=1,
    max_size=10,
    open=False,
    # LangGraph requires autocommit (setup() must commit its tables) and
    # dict_row (it reads columns by name).
    kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
)

try:
    pool.open(wait=True, timeout=10)
except PoolTimeout as e:
    pool.close()
    raise RuntimeError(
        "Could not connect to PostgreSQL. Check that the server is running, that "
        "the database exists, and that DATABASE_URL in .env is correct."
    ) from e

checkpointer = PostgresSaver(pool)
checkpointer.setup()

store = PostgresStore(pool)
store.setup()
