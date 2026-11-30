<div align="center">

# Multi-Tool Conversational AI Agent

**A routed, tool-augmented LLM agent with RAG, built on LangGraph and Mistral AI — with MCP integration, persistent memory, streaming responses and LangSmith observability.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)
![Mistral](https://img.shields.io/badge/LLM-Mistral%20AI-FF7000)
![RAG](https://img.shields.io/badge/RAG-ChromaDB%20%2B%20Mistral%20Embeddings-6A0DAD)
![MCP](https://img.shields.io/badge/Protocol-MCP-6A0DAD)
![LangSmith](https://img.shields.io/badge/Tracing-LangSmith-1C3C3C)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

</div>

---

## Overview

This project is a conversational agent that decides *how* to answer each message rather than sending everything through a single tool-calling loop. A lightweight **intent router** classifies every turn into one of three routes: direct chat, **RAG (retrieval from your personal document knowledge base)**, or external tools. The agent supports both built-in tools and externally hosted **MCP (Model Context Protocol) servers**, making it extensible without touching core code. Conversation state is checkpointed per thread, so sessions are resumable, and every run is traced for debugging and cost/latency analysis.

> **Status:** Core agent, routing, tooling, MCP integration, async streaming, persistence, tracing, and **RAG** are implemented.

### LangSmith trace

![LangSmith trace overview showing router, tool call and final response](assets/langsmith-trace-1.png)

![LangSmith trace detail showing latency and token usage](assets/langsmith-trace-2.png)

*A single turn traced end to end: router, tool agent, tool execution and final answer, with latency and token usage per step.*

## Table of Contents

- [Key Features](#key-features)
- [Architecture](#architecture)
- [RAG Pipeline](#rag-pipeline)
- [Design Decisions](#design-decisions)
- [Tool Catalog](#tool-catalog)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Configuration](#configuration)
- [Observability](#observability)
- [Known Limitations](#known-limitations)
- [Roadmap](#roadmap)

## Key Features

| Capability | Description |
|---|---|
| **3-way intent routing** | Structured-output router sends each turn to plain chat, RAG, or external tools — minimising cost and avoiding spurious tool calls. |
| **RAG (personal knowledge base)** | Upload PDFs, DOCX, TXT, Markdown, or paste text. Documents are chunked, embedded via Mistral Embeddings, and stored in a local ChromaDB. MMR retrieval for diverse, relevant results. Sources are cited in every answer. |
| **MCP integration** | `MultiServerMCPClient` loads tools from any number of remote MCP servers at startup. New servers are added with a one-line config entry — no code changes required. |
| **Deterministic overrides** | Messages containing URLs bypass the LLM router and go straight to the tool path. |
| **Fail-safe behavior** | If router inference fails, the system defaults to the tool agent. If an MCP server is offline, it is silently skipped. |
| **Tool-calling loop** | Agent ↔ `ToolNode` cycle runs until the model returns a final answer with no pending tool calls. |
| **Async everywhere** | Graph nodes, checkpointer and MCP calls are all async. A dedicated background event loop bridges Streamlit's sync runtime to the async graph via a thread-safe queue. |
| **Persistent memory** | Per-thread checkpointing via LangGraph `AsyncSqliteSaver`; prior threads can be listed and resumed. |
| **Streaming** | Responses are streamed token-by-token to the UI. A live `st.status()` widget shows which tool (or RAG retrieval) is running. |
| **Tracing** | End-to-end LangSmith traces covering router decisions, tool calls, latency and token usage. |

## Architecture

```mermaid
flowchart TD
    U([User message]) --> R[Router node<br/>structured-output LLM]
    R -->|route = chat| C[chat_node<br/>LLM, no tools]
    R -->|route = rag| RAG[rag_node<br/>ChromaDB retrieval + LLM]
    R -->|route = tools| A[tool_agent<br/>LLM with bound tools]
    A -->|tool calls present| T[ToolNode<br/>built-in + MCP tools]
    T --> A
    A -->|no tool calls| E([END])
    C --> E
    RAG --> E

    subgraph KB["Knowledge Base (RAG)"]
      UP[Document Upload<br/>PDF / DOCX / TXT / MD]
      CH[Chunking<br/>RecursiveCharacterTextSplitter]
      EM[Mistral Embeddings<br/>mistral-embed]
      VDB[(ChromaDB<br/>chroma_db/)]
      UP --> CH --> EM --> VDB
      VDB -->|MMR retrieval| RAG
    end

    subgraph MCP["MCP Servers (streamable_http / sse)"]
      M1[expense tracker]
      M2[custom server ...]
    end
    T --> MCP

    subgraph Persistence
      S[(AsyncSqliteSaver<br/>chatbot.db)]
    end
    R -.state.-> S
    A -.state.-> S
    C -.state.-> S
    RAG -.state.-> S
```

### Graph state

```python
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]   # reducer appends messages
    route: Literal["tools", "chat", "rag"]                 # router decision for the current turn
```

### Request lifecycle

1. **Route.** If the latest message contains `http://` or `https://`, route directly to `tools`. Otherwise the router LLM receives context from the last three user messages plus the latest message, and a hint about whether the knowledge base is populated, returning a typed `RouterState(route=...)`.
2. **Execute.**
   - `chat` → single async LLM call.
   - `rag` → retrieve top-5 chunks from ChromaDB (MMR), inject them as context, call the LLM with a citation-enforcing system prompt.
   - `tools` → async agent call with all bound tools (built-in + RAG search + MCP); `tools_condition` loops through `ToolNode` until no further tool calls are requested.
3. **Persist.** The `AsyncSqliteSaver` checkpointer writes state per step under the conversation's `thread_id`.
4. **Stream.** Token chunks flow from the async loop through a `queue.Queue` to Streamlit's sync `write_stream` generator.
5. **Trace.** The full run is recorded in LangSmith.

## RAG Pipeline

The RAG system lives in `rag_pipeline.py` and is fully self-contained. It is production-ready for single-user / small-team use.

### Document ingestion

```
Document → RecursiveCharacterTextSplitter (800 chars, 150 overlap)
         → Mistral Embeddings API (mistral-embed)
         → ChromaDB (file-backed, chroma_db/)
```

| Format | Library |
|---|---|
| PDF | `pypdf` |
| DOCX / DOC | `python-docx` |
| TXT / MD / RST / CSV | built-in |
| Raw text | `ingest_text()` API |

### Retrieval

- **MMR (Maximal Marginal Relevance):** balances relevance against diversity, so the agent gets varied context rather than near-duplicate passages.
- **Chunk deduplication:** SHA-256-based IDs prevent re-ingesting content that is already in the store.
- **Source attribution:** every retrieved chunk carries a `source` label, which the LLM is instructed to cite.

### Public API (`rag_pipeline.py`)

| Function | Description |
|---|---|
| `ingest_file(path, source_label)` | Ingest a local file; returns chunks added |
| `ingest_text(text, source_label)` | Ingest raw text; returns chunks added |
| `retrieve(query, k=5)` | Return top-k `RetrievedChunk` objects |
| `list_sources()` | List all ingested sources with chunk counts |
| `delete_source(label)` | Remove all chunks for a source |
| `clear_all()` | Wipe the entire collection |
| `collection_count()` | Total chunks in the store |

### Sidebar UI

The Streamlit sidebar includes a **📚 Knowledge Base** panel where you can:
- Upload files (PDF, TXT, MD, DOCX, CSV)
- Paste raw text with a source name
- See all ingested sources and their chunk counts
- Delete individual sources or the entire knowledge base

## Design Decisions

| Decision | Rationale | Trade-off |
|---|---|---|
| **3-way router (chat / rag / tools)** | Avoids running retrieval on questions that don't need it; avoids web searches for document questions. | One extra LLM call per turn; routing errors can misdirect a query. |
| **Mistral Embeddings (mistral-embed)** | Same provider as the LLM — one API key, one billing account, consistent quality. | Embedding calls are synchronous; a large ingestion job is slower than a local model. |
| **ChromaDB (file-backed)** | Zero infrastructure — just a folder. No Docker, no server, no config. | Not designed for multi-user concurrent writes; Pgvector or Pinecone are the natural upgrade paths. |
| **MMR retrieval** | Returns diverse passages, reducing the risk of the LLM seeing only near-duplicate chunks. | Slightly slower than pure similarity search. |
| **SHA-256 chunk IDs** | Deterministic deduplication prevents bloating the store on repeated uploads. | Chunk-level dedup: a document with the same text but a different source label will be re-ingested. |
| **System prompt citation enforcement** | The RAG node always instructs the LLM to cite sources and stay grounded in the retrieved context. | The LLM may still hallucinate; this is not a 100% guarantee. |
| **Separate router instead of always binding tools** | Many turns need no tools. Routing them to a tool-free path reduces prompt size and avoids spurious tool calls. | One extra LLM call per turn. |
| **Router fails open to `tools`** | The tool agent is a superset: it can answer directly or call tools, so a router failure degrades gracefully. | Failures cost more tokens than the chat path would have. |
| **MCP via `streamable_http` / `sse` only** | Stdio transport is unreliable from inside a venv on Windows. | Requires MCP servers to be network-accessible. |
| **`AsyncSqliteSaver`** | Zero-infrastructure async persistence compatible with the async graph. | Not designed for concurrent multi-user production; Postgres is the natural upgrade path. |

## Tool Catalog

### Built-in tools (`chatbot_tools.py`)

| Tool | Purpose |
|---|---|
| `search_knowledge_base` | **RAG** — search uploaded documents and return cited passages |
| `web_search` | Current events, breaking news, recent prices |
| `wikipedia` | Encyclopedic look-ups: people, places, history, concepts |
| `arxiv_search` | Research papers in physics, CS, mathematics, AI / ML |
| `pubmed_search` | Medical and life-science literature |
| `youtube_search` | Finding YouTube videos on any topic |
| `fetch_url` | Read and summarise a web page from a user-pasted link |
| `get_current_datetime` | Current date, time, and day of the week (any IANA timezone) |
| `get_weather` | Current conditions and 3-day forecast for any city |
| `convert_currency` | Live exchange-rate conversion between any two currencies |
| `stock_news` | Recent news articles for a stock ticker |
| `calculator` | Exact arithmetic, algebra, percentages, powers, roots |
| `unit_converter` | Length, mass, temperature, volume, speed, area and more |

### MCP tools (pluggable)

| Server (example) | Transport | Capability |
|---|---|---|
| `expense` (FastMCP) | `streamable_http` | Expense tracking and querying |
| *(your server)* | `streamable_http` / `sse` | Any custom capability |

## Tech Stack

| Layer | Technology |
|---|---|
| Orchestration | LangGraph (`StateGraph`, `ToolNode`, `AsyncSqliteSaver`) |
| LLM | Google Gemini via `langchain-google-genai` (`gemini-3.5-flash-lite`) |
| Embeddings | Google Gemini (`gemini-embedding-2`) via `langchain-google-genai` |
| Vector store | FAISS (file-backed) via `langchain-community` + `faiss-cpu` |
| Document loading | `pypdf`, `python-docx`, built-in |
| Text splitting | `langchain-text-splitters` (`RecursiveCharacterTextSplitter`) |
| MCP | `langchain-mcp-adapters` |
| Schema validation | Pydantic v2 |
| UI | Streamlit (async-bridged via `queue.Queue` + background event loop) |
| Persistence | SQLite (`aiosqlite`, async) |
| Observability | LangSmith |
| Config | `python-dotenv` |

## Project Structure

```
.
├── chatbot_backend.py     # Graph: 3-way router, chat/rag/tool nodes, checkpointer
├── chatbot_tools.py       # Tool implementations (incl. search_knowledge_base)
├── chatbot_frontend.py    # Streamlit UI with streaming, KB panel, thread management
├── rag/                   # Modular parent-child RAG pipeline (FAISS + Gemini embeddings)
│   ├── config.py
│   ├── loader.py
│   ├── chunker.py
│   ├── embedder.py
│   ├── store.py
│   ├── retriever.py
│   ├── ingestor.py
│   ├── rag_pipeline.py
│   └── tool.py
├── eval/                  # Evaluation suite (router accuracy, tool-call success, RAG LLM-as-judge)
│   ├── dataset.py
│   ├── evaluator.py
│   └── run_eval.py
├── faiss_index/           # FAISS vector store + parent metadata (auto-created on first ingest)
├── chatbot.db             # SQLite conversation checkpoints
├── assets/
│   ├── langsmith-trace-1.png
│   └── langsmith-trace-2.png
├── basic_chatbot.py       # Simpler baseline version
├── requirements.txt
└── env.example            # Template for required environment variables
```

## Getting Started

**Prerequisites:** Python 3.10+, a [Mistral API key](https://console.mistral.ai/), and optionally a [LangSmith](https://smith.langchain.com/) account.

```bash
# 1. Clone
git clone https://github.com/Ankitkumar1141/ChatBot.git
cd ChatBot

# 2. Create and activate a virtual environment
python -m venv chatbot_venv
# Windows:
chatbot_venv\Scripts\activate
# macOS / Linux:
source chatbot_venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp env.example .env              # then fill in your keys

# 5. Run
streamlit run chatbot_frontend.py
```

### Using the Knowledge Base

1. **Upload documents** — open the **📚 Knowledge Base** panel in the sidebar and drag-drop files (PDF, DOCX, TXT, Markdown, CSV), or paste raw text.
2. **Ask questions** — the router automatically detects knowledge-base questions and uses RAG. You can also trigger it explicitly: *"According to my documents, what is…"*
3. **View sources** — the assistant always cites the source document in its answers.
4. **Manage** — delete individual sources or wipe the entire knowledge base from the sidebar.

### Environment variables for RAG

| Variable | Default | Description |
|---|---|---|
| `CHROMA_PERSIST_DIR` | `chroma_db` | Folder where ChromaDB stores its data |
| `CHROMA_COLLECTION` | `chatbot_rag` | ChromaDB collection name |
| `MISTRAL_EMBED_MODEL` | `mistral-embed` | Mistral embedding model |
| `RAG_CHUNK_SIZE` | `800` | Characters per chunk |
| `RAG_CHUNK_OVERLAP` | `150` | Overlap between adjacent chunks |
| `RAG_RETRIEVAL_K` | `5` | Chunks returned per query |

### Adding an MCP server

Open `chatbot_backend.py`, find `MCP_SERVERS`, and add an entry:

```python
MCP_SERVERS = {
    "my_server": {
        "transport": "streamable_http",   # or "sse"
        "url": "https://your-server.example.com/mcp",
    },
}
```

Restart the app — the new server's tools are loaded automatically at startup.

## Evaluation Suite

An automated evaluation suite lives in `eval/` and benchmarks three dimensions:

1. **Router Accuracy** — 12 labeled queries across `chat`, `rag`, and `tools` (including URL overrides).
2. **Tool-Call Success Rate** — end-to-end tool invocation, non-error `ToolMessage` execution, and answer verification.
3. **RAG Answer Quality (LLM-as-Judge)** — scores `context_relevance`, `faithfulness`, and `answer_relevance` (1–5), plus source citation rate and expected fact coverage against a temporary fixture document.

```bash
# Run all suites and export JSON report
python -m eval.run_eval --suite all --output eval/results.json

# Run a single suite
python -m eval.run_eval --suite router
python -m eval.run_eval --suite tools
python -m eval.run_eval --suite rag
```

## Configuration

| Variable | Required | Description |
|---|---|---|
| `GEMINI_API_KEY` | Yes | Google Gemini API key (used for both chat LLM and embeddings). |
| `GEMINI_CHAT_MODEL` | No | Gemini chat model. Defaults to `gemini-3.5-flash-lite`. |
| `GEMINI_EMBED_MODEL` | No | Gemini embedding model. Defaults to `gemini-embedding-2`. |
| `FAISS_INDEX_DIR` | No | Folder where FAISS index and metadata are stored. Defaults to `faiss_index`. |
| `LANGSMITH_TRACING` | No | Set to `true` to enable tracing. |
| `LANGSMITH_API_KEY` | No | LangSmith API key. |
| `LANGSMITH_PROJECT` | No | Project name under which traces are grouped. |
| `LANGSMITH_ENDPOINT` | No | LangSmith API endpoint. Defaults to `https://api.smith.langchain.com`. |

## Observability

With tracing enabled, each conversation turn produces a LangSmith trace showing:

- the router's decision (`chat` / `rag` / `tools`) and the input it saw
- for RAG turns: the retrieved chunks and the prompt sent to the LLM
- every LLM call, tool invocation (including MCP and RAG search) and tool result in order
- latency and token usage per step

## Known Limitations

- **Limited routing context.** The router sees only the last three user messages, truncated.
- **MCP tools loaded once at startup.** A restart is needed to pick up newly online servers.
- **MCP transport: HTTP only.** Stdio transport is intentionally excluded for Windows compatibility.
- **Single-node persistence.** `AsyncSqliteSaver` and FAISS (file-backed) are for local/single-user use, not concurrent multi-user deployment.
- **Embedding calls are synchronous.** Large document ingestion jobs block the event loop briefly.
- **No CI workflow yet.**

## Roadmap

**Completed**
- [x] LangGraph agent with LLM-based intent router
- [x] Multi-tool calling loop (13 built-in tools incl. RAG search)
- [x] Persistent multi-thread memory (AsyncSqliteSaver / SQLite)
- [x] Async graph with token-level streaming
- [x] LangSmith tracing
- [x] MCP integration — `MultiServerMCPClient` with `streamable_http` / `sse` transport
- [x] **RAG pipeline** — parent-child chunking, document ingest (PDF/DOCX/TXT/MD/CSV), Gemini embeddings (`gemini-embedding-2`), FAISS vector store, source citations, Streamlit upload UI, 3-way router
- [x] **Evaluation suite** — labeled set for router accuracy, tool-call success rate, and RAG answer quality (LLM-as-judge)

**In progress / planned**
- [ ] **Human-in-the-loop approval** for side-effect tools using LangGraph interrupts
- [ ] **Tests and CI:** unit tests for tools, routing logic, and RAG pipeline; GitHub Actions workflow
- [ ] **Containerization and deployment:** Dockerfile and a hosted demo
- [ ] **Persistence upgrade:** Postgres checkpointer + pgvector for multi-user scenarios

## Author

**Ankit Kumar** · [GitHub](https://github.com/Ankitkumar1141)
