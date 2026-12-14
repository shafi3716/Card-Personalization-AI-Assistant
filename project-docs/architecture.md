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
