import queue
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

from chatbot_backend import chatbot, retrieve_all_threads, submit_async_task
from rag import (
    child_count,
    clear_all,
    delete_source,
    ingest_text,
    ingest_uploaded_bytes,
    list_sources,
)

st.set_page_config(page_title="Multi-Tool AI Agent", page_icon="🧠", layout="centered")


def generate_thread_id() -> str:
    return str(uuid.uuid4())


def add_thread(thread_id: str) -> None:
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def reset_chat() -> None:
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


def _extract_text(content) -> str:
    """Extract plain text from a string or Gemini-style content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text" and block.get("text"):
                    parts.append(str(block["text"]))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return str(content) if content else ""


def load_conversation(thread_id: str) -> list[dict]:
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    raw: list = state.values.get("messages", [])
    result = []
    for msg in raw:
        if isinstance(msg, HumanMessage):
            result.append({"role": "user", "content": _extract_text(msg.content)})
        elif isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
            text = _extract_text(msg.content)
            if text:
                result.append({"role": "assistant", "content": text})
    return result


if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

if "rag_sources" not in st.session_state:
    st.session_state["rag_sources"] = list_sources()

add_thread(st.session_state["thread_id"])

st.sidebar.title("🧠 Multi-Tool AI Agent")
st.sidebar.caption("Mistral AI · LangGraph · MCP · RAG · LangSmith")

if st.sidebar.button("➕  New Chat", use_container_width=True):
    reset_chat()

st.sidebar.divider()

with st.sidebar.expander("📚 Knowledge Base", expanded=True):
    total_chunks = child_count()
    sources = st.session_state["rag_sources"]

    if total_chunks == 0:
        st.info("No documents uploaded yet.")
    else:
        st.success(
            f"**{total_chunks}** chunk(s) indexed across **{len(sources)}** source(s)"
        )

    if sources:
        st.markdown("**Ingested sources:**")
        for src in sources:
            col1, col2 = st.columns([4, 1])
            col1.markdown(
                f"📄 `{src['source']}`  \n"
                f"<small>{src['chunk_count']} child chunk(s)</small>",
                unsafe_allow_html=True,
            )
            if col2.button("🗑", key=f"del_{src['source']}", help=f"Remove {src['source']}"):
                n = delete_source(src["source"])
                st.session_state["rag_sources"] = list_sources()
                st.toast(f"Removed {n} chunk(s) from '{src['source']}'.", icon="🗑")
                st.rerun()

        st.divider()

    st.markdown("**Upload documents**")
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "txt", "md", "docx", "csv", "rst"],
        accept_multiple_files=True,
        help="Supported: PDF, DOCX, TXT, Markdown, CSV, RST",
        label_visibility="collapsed",
    )

    if uploaded_files:
        any_added = False
        for uf in uploaded_files:
            with st.spinner(f"Ingesting '{uf.name}' …"):
                try:
                    n = ingest_uploaded_bytes(
                        file_bytes=uf.read(),
                        file_name=uf.name,
                        source_label=uf.name,
                    )
                    if n > 0:
                        st.success(f"✅ **{uf.name}** — {n} chunk(s) indexed.")
                        any_added = True
                    else:
                        st.info(f"ℹ️ **{uf.name}** already in knowledge base.")
                except Exception as exc:
                    st.error(f"❌ **{uf.name}**: {exc}")
        if any_added:
            st.session_state["rag_sources"] = list_sources()
            st.rerun()

    st.markdown("**Or paste text**")
    with st.form("paste_text_form", clear_on_submit=True):
        paste_label = st.text_input("Source name", placeholder="e.g. meeting-notes-Q4")
        paste_text = st.text_area(
            "Text content", height=120, placeholder="Paste any text here…"
        )
        submitted = st.form_submit_button("➕ Add to knowledge base")
        if submitted:
            if not paste_label.strip():
                st.warning("Enter a source name.")
            elif not paste_text.strip():
                st.warning("Enter some text content.")
            else:
                with st.spinner("Ingesting text …"):
                    try:
                        n = ingest_text(paste_text.strip(), paste_label.strip())
                        if n > 0:
                            st.success(f"✅ '{paste_label}' — {n} chunk(s) added.")
                            st.session_state["rag_sources"] = list_sources()
                            st.rerun()
                        else:
                            st.info("No new chunks (possible duplicate).")
                    except Exception as exc:
                        st.error(f"❌ Ingestion failed: {exc}")

    if total_chunks > 0:
        st.divider()
        if st.button(
            "🗑 Clear entire knowledge base",
            use_container_width=True,
            type="secondary",
        ):
            clear_all()
            st.session_state["rag_sources"] = []
            st.toast("Knowledge base cleared.", icon="🗑")
            st.rerun()

st.sidebar.divider()
st.sidebar.subheader("Past Conversations")

for thread_id in st.session_state["chat_threads"][::-1]:
    label = f"💬 …{str(thread_id)[-8:]}"
    if st.sidebar.button(label, key=f"thread_{thread_id}", use_container_width=True):
        st.session_state["thread_id"] = thread_id
        st.session_state["message_history"] = load_conversation(thread_id)

kb_count = child_count()
if kb_count > 0:
    src_count = len(list_sources())
    st.caption(
        f"🗂 Knowledge base active — **{kb_count}** chunk(s) from "
        f"**{src_count}** source(s).  "
        f"Ask me anything about your documents!"
    )

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Type your message…")

if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    CONFIG = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {"thread_id": st.session_state["thread_id"]},
        "run_name": "chat_turn",
    }

    with st.chat_message("assistant"):
        status_holder: dict = {"box": None}

        def ai_only_stream():
            event_queue: queue.Queue = queue.Queue()

            async def run_stream():
                try:
                    async for chunk, metadata in chatbot.astream(
                        {"messages": [HumanMessage(content=user_input)]},
                        config=CONFIG,
                        stream_mode="messages",
                    ):
                        event_queue.put(("chunk", chunk, metadata))
                except Exception as exc:
                    event_queue.put(("error", exc, None))
                finally:
                    event_queue.put(("done", None, None))

            submit_async_task(run_stream())

            while True:
                kind, payload, metadata = event_queue.get()

                if kind == "done":
                    break
                if kind == "error":
                    raise payload

                chunk, meta = payload, metadata
                node = meta.get("langgraph_node", "") if meta else ""

                if isinstance(chunk, ToolMessage):
                    tool_name = getattr(chunk, "name", "tool")
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"🔧 Running `{tool_name}` …", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"🔧 Running `{tool_name}` …",
                            state="running",
                            expanded=True,
                        )

                if node == "rag_node" and status_holder["box"] is None:
                    status_holder["box"] = st.status(
                        "🔍 Searching knowledge base …", expanded=False
                    )

                if (
                    node in ("chat_node", "tool_agent", "rag_node")
                    and isinstance(chunk, AIMessageChunk)
                    and chunk.content
                ):
                    text = _extract_text(chunk.content)
                    if text:
                        yield text

        ai_message = st.write_stream(ai_only_stream())

        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="✅ Done", state="complete", expanded=False
            )

    if ai_message:
        st.session_state["message_history"].append(
            {"role": "assistant", "content": ai_message}
        )
