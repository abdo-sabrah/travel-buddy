"""
CONCEPT: message content isn't always a plain string.
---------------------------------------------------
Most models return `AIMessage.content` as a plain `str`. "Thinking" models
like Gemini 2.5 Flash instead return a LIST of content blocks, e.g.:

    [{"type": "text", "text": "..."}, {"type": "thought_signature", ...}]

The extra blocks (thought signatures, etc.) are how the model keeps track
of its own reasoning across turns when you send the message history back
to it — you should leave them in `state["messages"]` untouched so the next
LLM call still has them. But when you just want to SHOW the reply to a
user, you need to pull out only the text parts.
"""
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

# search_web starts its result with this when a search could not run.
SEARCH_FAILED = "SEARCH FAILED:"

SEARCH_WARNING = (
    "⚠️ **Web search failed**, so this answer isn't based on current web results. "
    "Double-check prices, opening hours and other details."
)


def extract_text(content) -> str:
    """Return the human-readable text of an AIMessage.content, whether it's
    a plain string or a list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)


def reply_text(messages: list[AnyMessage]) -> str:
    """The final reply of a turn, with a warning added if the agent tried to
    search and every search failed. Done in code rather than left to the model,
    which may answer from memory without mentioning it."""
    reply = extract_text(messages[-1].content)
    searches = []
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            break  # only look at the current turn
        if isinstance(msg, ToolMessage) and msg.name == "search_web":
            searches.append(extract_text(msg.content))
    if searches and all(s.startswith(SEARCH_FAILED) for s in searches):
        reply += f"\n\n{SEARCH_WARNING}"
    return reply


def chat_title(first_message: str) -> str:
    """A one-line title for a chat, taken from its first message."""
    title = " ".join(first_message.split())
    return title if len(title) <= 40 else title[:39] + "…"


def transcript(messages: list[AnyMessage]) -> list[dict]:
    """Turn saved graph messages back into what the user saw: their messages
    and the final replies, without tool calls and tool results."""
    shown = []
    for i, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            shown.append({"role": "user", "content": extract_text(msg.content)})
        elif isinstance(msg, AIMessage) and not msg.tool_calls:
            shown.append({"role": "assistant", "content": reply_text(messages[: i + 1])})
    return shown
