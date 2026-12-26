# 🧭 Travel Buddy

A travel-planning chatbot built with [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview).
It plans trips day by day, searches the web for current information, and
remembers what each user likes and dislikes. It is also a learning project: each
core LangGraph concept has a clear place in the code.

![Travel Buddy planning a two-day trip to Rome, with past chats in the sidebar](docs/screenshots/trip-plan.png)

## Features

- **Trip planning:** day-by-day itineraries with rough costs
- **Web search:** Tavily search plus page reading, with a visible warning if search fails
- **Memory:** chats and per-user preferences stored in PostgreSQL
- **Past chats:** reopen any saved chat from the sidebar, including one still waiting for approval
- **Human approval:** a preference is saved only after the user approves it
- **Guardrail:** off-topic, booking and sensitive-data requests are declined, each with its own reply
- **Redaction:** common forms of emails, passwords, card and passport numbers are removed before a message is sent or saved
- **Tracing:** optional LangSmith traces of every step

## Screenshots

**Asks before remembering a preference**

![Approval prompt with Approve and Reject buttons for saving "street food"](docs/screenshots/approval.png)

**Declines other topics, and removes passwords before they are sent or saved**

![Two declined requests, with the email and password replaced by placeholders](docs/screenshots/guardrail.png)

## How it works

```mermaid
flowchart TD
    U([User message]) --> X[Redact secrets]
    X --> G{guardrail}
    G -- not travel --> R([Fixed reply])
    G -- travel --> A[agent]
    A -- needs information --> T[tools: search_web, scrape_page]
    T --> A
    A -- like or dislike --> H[human_review: approve or reject]
    H --> A
    A -- done --> E([Reply])
```

## Project structure

```
├── app.py               Streamlit interface
├── cli.py               Terminal interface
├── requirements.txt
├── .env.example         Template for your settings
├── docs/screenshots/    Images used in this README
└── travel_buddy/
    ├── config.py        Gemini models
    ├── db.py            PostgreSQL connection, checkpointer and store
    ├── graph.py         The LangGraph graph and the agent's system prompt
    ├── guardrail.py     Message categories and their replies
    ├── memory.py        User preferences and the list of past chats
    ├── redact.py        Removes secrets from messages
    ├── state.py         Graph state and reducers
    ├── tools.py         Web search, page reading, preference proposal
    └── util.py          Reply text, chat transcript and the failed-search warning
```

## Setup

You need Python 3.11+ and a running [PostgreSQL](https://www.postgresql.org/download/) server.

1. Install the packages:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Create an empty database. The tables are created on first run.

   ```bash
   psql -U postgres -c "CREATE DATABASE travel_buddy;"
   ```

3. Copy `.env.example` to `.env` and fill it in:

   | Setting | Required | Where to get it |
   |---|---|---|
   | `GOOGLE_API_KEY` | Yes | [Google AI Studio](https://aistudio.google.com/apikey) |
   | `DATABASE_URL` | Yes | Your PostgreSQL connection string |
   | `TAVILY_API_KEY` | For web search | [Tavily](https://app.tavily.com) |
   | `LANGSMITH_API_KEY` | For tracing | [LangSmith](https://smith.langchain.com) → Settings → API Keys |

   Not using LangSmith? Set `LANGSMITH_TRACING=false`.

## Run

```bash
streamlit run app.py
```

Or in the terminal:

```bash
python cli.py
```

## Try it

| Message | What it shows |
|---|---|
| "Search the web for a budget 3-day plan for Rome" | Web search and planning |
| "I really like street food" | Pauses for approval, then appears in the sidebar |
| "What do I like?" in a **new conversation** | Long-term memory |
| The same question with a different **User id** | Memory is separate per user |
| "Write me a Python script" | Off-topic reply |
| "Remember my email and password for booking" | Sensitive-data reply |

## LangGraph concepts

| Concept | Where |
|---|---|
| State and reducers | `state.py`: built-in `add_messages` and a custom `append_unique` |
| Short-term memory | `db.py`: `PostgresSaver`, one conversation per `thread_id` |
| Long-term memory | `memory.py`: `PostgresStore`, shared across a user's conversations |
| Human-in-the-loop | `graph.py`: `interrupt()`; `app.py` and `cli.py`: `Command(resume=...)` |
| Routing | `graph.py`: `guardrail_node` and `route_after_agent` |
| Tools | `tools.py`, run by LangGraph's `ToolNode` |

## Customize

- **Model:** change `llm` or `guardrail_llm` in `config.py`. Gemini's free daily quota is counted per model.
- **Allowed topics:** edit `GUARDRAIL_PROMPT`, `Category` and `REPLIES` in `guardrail.py`.
- **Agent behaviour:** edit `SYSTEM_PROMPT` in `graph.py`.

## Privacy and limits

- LangSmith traces include the chat text and saved preferences.
- Redaction uses patterns and can miss unusual wording. Don't enter real passwords or card numbers.
- There is no login: anyone who can open the app can type any user id and read that user's chats and preferences. Add authentication before deploying it publicly.
- `LANGSMITH_ENDPOINT` in `.env.example` is for the AWS region. Change it to match your account.
