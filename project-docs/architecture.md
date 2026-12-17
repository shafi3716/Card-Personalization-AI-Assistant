# Architecture

## Big picture

```
                startup
docs/*.pdf ──► build_index() ──► kb_store/ (Chroma: chunks + vectors + metadata)
                                      ▲
                                      │ search_articles(query)
 user ──► chat loop ──► LangGraph ──► call_model ──► Groq LLM
  ▲           (main)                     │  ▲
  │                                      ▼  │ tool result
  └──────── final answer ◄────────── tools node (search_knowledge_base)
```

## Two ways to run it

| | Web (`server.py`) | Terminal (`main.py`) |
|---|---|---|
| Start | `uv run uvicorn server:app --reload` | `uv run python main.py` |
| Conversation memory | LangGraph `InMemorySaver`, one `thread_id` per browser chat | A Python list in the chat loop |
| Output | Streamed live over SSE | Printed when complete |

Both use the same graph from `build_agent()` and the same `SYSTEM_PROMPT`.

## Web streaming (`server.py` + `static/index.html`)

```
Browser                                   FastAPI
 POST /chat {message, thread_id} ───────►  agent.astream(stream_mode=["messages","updates"])
 ◄── event: tool    {"query": ...}           "updates": call_model returned a tool call
 ◄── event: sources {"titles": [...]}        "updates": tools node returned passages
 ◄── event: token   {"text": ...}            "messages": a piece of LLM text from call_model
 ◄── event: done | error
```

- **Server:** `stream_answer()` turns LangGraph's stream into SSE events. Token chunks are only sent when they come from the `call_model` node. The first message of a new `thread_id` gets `SYSTEM_PROMPT` in front of it. `build_index()` runs once at startup (FastAPI `lifespan`).
- **Browser:** `EventSource` only supports GET, so the page POSTs with `fetch()` and splits the response on blank lines itself (`readEvents`). Answer text is re-rendered as Markdown at most once per animation frame. "Stop" aborts the request. "New chat" reloads the page, which creates a new `thread_id`.
- **Memory** is lost when the server restarts. A request that fails halfway can leave a thread in a bad state; "New chat" fixes it.

## Startup (`main()` in `main.py`)

1. `load_dotenv()` reads `GROQ_API_KEY`. The program stops with setup instructions if the key is missing.
2. `build_index()` brings `kb_store/` up to date with `docs/` (see [knowledge-base.md](knowledge-base.md)).
3. The chat loop starts with `conversation_messages = [SYSTEM_PROMPT]`.

## One question, step by step

1. The user's text is added to `conversation_messages` as a `HumanMessage`.
2. `agent.invoke({"messages": conversation_messages})` runs the graph:
   - **`call_model`** sends the whole message list to the LLM, which has the tools bound to it. Before and after the call it writes to the console log and to `llm_messages.log`.
   - **`tools_condition`** checks the reply. If it contains tool calls, the graph goes to the **`tools`** node. Otherwise it ends.
   - The **`tools`** node (LangGraph's `ToolNode`) runs `search_knowledge_base(query)`. That calls `search_articles()` and returns the top 5 passages, each under a `### <document> - page <n>` heading.
   - The graph goes back to `call_model`, so the LLM sees the passages. It may search again or answer.
3. The last message is printed as the answer, and `conversation_messages` is replaced with the full result. The next question therefore sees the whole history, tool calls and results included.

## State

`AgentState` holds only `messages`. Its `add_messages` reducer appends new messages instead of replacing the list. Nothing is saved between program runs except `kb_store/` and the log file.

## Files

- `main.py`: everything about the agent and the conversation.
- `knowledge_base.py`: everything about documents (reading, indexing, searching) plus the LLM message log writer.

Keep this split. The agent should only call `build_index()`, `search_articles()` and `write_llm_message_log()`, so the storage or search method can change without touching `main.py`.
