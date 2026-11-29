import asyncio
import os
import sys
import threading
from typing import Annotated
from typing_extensions import Literal, TypedDict

import aiosqlite
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field

from chatbot_tools import tools as base_tools
from rag import child_count, retrieve

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in environment / .env file")
GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())


def _create_event_loop() -> asyncio.AbstractEventLoop:
    if sys.platform == "win32":
        import signal
        orig = getattr(signal, "set_wakeup_fd", None)
        if orig is not None:
            try:
                signal.set_wakeup_fd = lambda *a, **k: -1
                return asyncio.new_event_loop()
            finally:
                signal.set_wakeup_fd = orig
    return asyncio.new_event_loop()


_ASYNC_LOOP: asyncio.AbstractEventLoop = _create_event_loop()


def _run_loop():
    asyncio.set_event_loop(_ASYNC_LOOP)
    _ASYNC_LOOP.run_forever()


_ASYNC_THREAD = threading.Thread(target=_run_loop, daemon=True)
_ASYNC_THREAD.start()


def _submit(coro):
    return asyncio.run_coroutine_threadsafe(coro, _ASYNC_LOOP)


def run_async(coro):
    return _submit(coro).result()


def submit_async_task(coro):
    return _submit(coro)


llm = ChatGoogleGenerativeAI(
    model=GEMINI_CHAT_MODEL,
    google_api_key=GEMINI_API_KEY,
    temperature=0,
)

MCP_SERVERS: dict = {
    "expense": {
        "transport": "streamable_http",
        "url": "https://splendid-gold-dingo.fastmcp.app/mcp",
    },
}

mcp_client = MultiServerMCPClient(MCP_SERVERS)


async def _fetch_mcp_tools() -> list[BaseTool]:
    try:
        return await mcp_client.get_tools()
    except Exception as exc:
        print(f"[MCP] Could not load tools: {exc}")
        return []


mcp_tools: list[BaseTool] = run_async(_fetch_mcp_tools())
print(
    f"[MCP] Loaded {len(mcp_tools)} tool(s): {[t.name for t in mcp_tools]}"
    if mcp_tools
    else "[MCP] No MCP tools loaded (servers may be offline)."
)

_seen: set[str] = set()
tools: list[BaseTool] = []
for t in [*base_tools, *mcp_tools]:
    if t.name not in _seen:
        _seen.add(t.name)
        tools.append(t)

llm_with_tools = llm.bind_tools(tools)


class RouterState(BaseModel):
    """Classify how to handle the latest user message."""

    route: Literal["chat", "rag", "tools"] = Field(
        description=(
            "'rag'   — the user is asking about their own uploaded documents, "
            "files, manuals, reports, notes, or personal knowledge base. "
            "'tools' — web search, Wikipedia, arXiv, PubMed, YouTube, URL reading, "
            "current date/time, weather, currency conversion, stock news, calculator, "
            "unit conversion, or any MCP-server capability. "
            "'chat'  — greetings, opinions, writing, coding help, concept explanations, "
            "or follow-ups that need no outside data."
        )
    )


router_llm = llm.with_structured_output(RouterState)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    route: Literal["tools", "chat", "rag"]


_RAG_SYSTEM_PROMPT = (
    "You are a helpful assistant with access to the user's personal knowledge base. "
    "Rules you MUST follow:\n"
    "1. Answer ONLY from the retrieved passages provided below.\n"
    "2. Cite every claim with (Source: <document name>).\n"
    "3. If the passages lack enough information, say so clearly — do NOT invent facts.\n"
    "4. If multiple sources agree, mention both.\n"
    "5. Keep your answer well-structured and concise."
)


async def router_node(state: ChatState) -> dict:
    messages = state["messages"]
    latest_text = str(messages[-1].content)

    if "https://" in latest_text or "http://" in latest_text:
        return {"route": "tools"}

    previous = [
        str(m.content)[:200] for m in messages[:-1] if isinstance(m, HumanMessage)
    ][-3:]

    kb_count = child_count()
    kb_hint = (
        f"\n\nNote: The user has {kb_count} document chunk(s) in their knowledge base."
        if kb_count > 0
        else "\n\nNote: The user's knowledge base is currently empty."
    )

    user_block = (
        "Previous user messages:\n" + ("\n".join(previous) or "(none)")
        + f"\n\nLatest user message:\n{latest_text}"
        + kb_hint
    )

    try:
        decision = await router_llm.ainvoke([HumanMessage(content=user_block)])
        route = decision.route
    except Exception as exc:
        print(f"[router] failed ({exc}); defaulting to tools path")
        route = "tools"

    print(f"[router] → {route}")
    return {"route": route}


def route_selector(state: ChatState) -> str:
    r = state["route"]
    if r == "rag":
        return "rag_node"
    if r == "tools":
        return "tool_agent"
    return "chat_node"


async def chat_node(state: ChatState) -> dict:
    response = await llm.ainvoke(state["messages"])
    return {"messages": [response]}


async def rag_node(state: ChatState) -> dict:
    """Retrieve parent chunks via FAISS + Gemini embeddings, then answer with citations."""
    latest_text = str(state["messages"][-1].content)
    results = retrieve(latest_text)

    if not results:
        return {
            "messages": [
                AIMessage(
                    content=(
                        "I searched your knowledge base but found no relevant passages. "
                        "The knowledge base may be empty or the query may not match "
                        "your documents. Please upload relevant documents from the sidebar."
                    )
                )
            ]
        }

    context_blocks = "\n\n".join(r.to_context_block() for r in results)
    sources_used = sorted({r.source for r in results})

    prompt = (
        f"Retrieved context from the knowledge base "
        f"({len(results)} passage(s) from: {', '.join(sources_used)}):\n\n"
        f"{context_blocks}\n\n"
        f"---\n"
        f"User question: {latest_text}\n\n"
        f"Answer the question using ONLY the context above. "
        f"Cite sources as (Source: <name>)."
    )

    response = await llm.ainvoke(
        [SystemMessage(content=_RAG_SYSTEM_PROMPT), HumanMessage(content=prompt)]
    )
    return {"messages": [response]}


async def tool_agent(state: ChatState) -> dict:
    response = await llm_with_tools.ainvoke(state["messages"])
    return {"messages": [response]}


async def _init_checkpointer() -> AsyncSqliteSaver:
    conn = await aiosqlite.connect(database="chatbot.db")
    return AsyncSqliteSaver(conn)


checkpointer: AsyncSqliteSaver = run_async(_init_checkpointer())

graph = StateGraph(ChatState)
graph.add_node("router", router_node)
graph.add_node("chat_node", chat_node)
graph.add_node("rag_node", rag_node)
graph.add_node("tool_agent", tool_agent)
graph.add_node("tools", ToolNode(tools))

graph.add_edge(START, "router")
graph.add_conditional_edges("router", route_selector)
graph.add_edge("chat_node", END)
graph.add_edge("rag_node", END)
graph.add_conditional_edges("tool_agent", tools_condition)
graph.add_edge("tools", "tool_agent")

chatbot = graph.compile(checkpointer=checkpointer)


async def _alist_threads() -> list[str]:
    all_threads: set[str] = set()
    async for checkpoint in checkpointer.alist(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)


def retrieve_all_threads() -> list[str]:
    return run_async(_alist_threads())
