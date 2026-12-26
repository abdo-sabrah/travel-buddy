"""
Streamlit interface for the LangGraph travel-planning assistant.

Run: streamlit run app.py

Sidebar lets you switch "User" — try asking as 'alice', mentioning something
you like when travelling, then switch to 'bob': bob won't know about it (long-term memory is
per-user). Switch back to 'alice' and start a NEW conversation (button in
sidebar): she still remembers, because long-term memory outlives the thread.
"""
import uuid
import streamlit as st
from langgraph.types import Command

from travel_buddy.graph import graph
from travel_buddy.memory import get_preferences, list_chats, save_chat
from travel_buddy.redact import redact
from travel_buddy.util import chat_title, reply_text, transcript

st.set_page_config(page_title="Travel Buddy", page_icon="🧭")
st.title("🧭 Travel Buddy")
st.caption("A LangGraph demo: messages · reducers · short/long-term memory · human-in-the-loop · tools")


def new_thread():
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.session_state.pending_interrupt = None


def open_chat(thread_id: str):
    """Load a saved chat from Postgres, including an approval still waiting."""
    state = graph.get_state({"configurable": {"thread_id": thread_id}})
    st.session_state.thread_id = thread_id
    st.session_state.messages = transcript(state.values.get("messages", []))
    st.session_state.pending_interrupt = state.interrupts[0].value if state.interrupts else None


with st.sidebar:
    st.header("👤 User")
    user_id = st.text_input("User id", value=st.session_state.get("user_id", "alice")).strip()
    if not user_id:
        st.warning("Enter a user id to start.")
        st.stop()
    if user_id != st.session_state.get("user_id"):
        st.session_state.user_id = user_id
        new_thread()
    if "thread_id" not in st.session_state:
        new_thread()

    if st.button("🔄 New conversation (same user)"):
        new_thread()
    st.caption(f"thread_id: `{st.session_state.thread_id[:8]}…`")
    st.caption("↳ short-term memory (this chat) resets. Long-term memory below does not.")

    st.divider()
    st.subheader("💬 Past chats")
    chats = list_chats(user_id)
    for chat in chats:
        st.button(
            chat["title"],
            key=f"chat-{chat['thread_id']}",
            on_click=open_chat,
            args=(chat["thread_id"],),
            disabled=chat["thread_id"] == st.session_state.thread_id,
            use_container_width=True,
        )
    if not chats:
        st.caption("_No chats yet._")

    st.divider()
    st.subheader("🧠 Long-term memory")
    st.caption(f"What I remember about **{user_id}**, across all conversations:")
    prefs = get_preferences(user_id)
    if prefs:
        for p in prefs:
            icon = "✅" if p["sentiment"] == "likes" else "🚫"
            st.write(f"{icon} {p['sentiment']} **{p['preference']}**")
    else:
        st.caption("_Nothing saved yet — tell me something you like/dislike when travelling!_")

config = {"configurable": {"thread_id": st.session_state.thread_id}}

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


def add_ai_reply(result: dict):
    reply = reply_text(result["messages"])
    st.session_state.messages.append({"role": "assistant", "content": reply})


# --- Human-in-the-loop approval UI ---
if st.session_state.get("pending_interrupt"):
    payload = st.session_state.pending_interrupt
    with st.chat_message("assistant"):
        st.warning(f"🤔 **Approval needed:** {payload['message']}")
        col1, col2 = st.columns(2)
        approve = col1.button("✅ Approve & remember", use_container_width=True)
        reject = col2.button("❌ Reject", use_container_width=True)

    if approve or reject:
        result = graph.invoke(Command(resume={"approved": approve}), config=config)
        st.session_state.pending_interrupt = None
        if "__interrupt__" in result:
            st.session_state.pending_interrupt = result["__interrupt__"][0].value
        else:
            add_ai_reply(result)
        st.rerun()

else:
    user_input = st.chat_input("Ask me to plan a trip, or tell me what you like/dislike when travelling…")
    if user_input:
        user_input = redact(user_input)  # before it is shown, sent or saved
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        title = chat_title(st.session_state.messages[0]["content"])
        save_chat(user_id, st.session_state.thread_id, title)

        with st.spinner("Thinking…"):
            result = graph.invoke(
                {"messages": [("user", user_input)], "user_id": user_id, "search_results": []},
                config=config,
            )

        if "__interrupt__" in result:
            st.session_state.pending_interrupt = result["__interrupt__"][0].value
        else:
            add_ai_reply(result)
        st.rerun()  # redraw, so the sidebar lists this chat too