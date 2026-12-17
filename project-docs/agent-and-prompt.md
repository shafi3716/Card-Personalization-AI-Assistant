# Agent, tool and system prompt (`main.py`)

## LLM

- `ChatGroq(model="openai/gpt-oss-120b")` through `langchain-groq`, with `bind_tools(TOOLS)`.
- The API key comes from `GROQ_API_KEY` in `.env`.
- Everything in the conversation is sent to Groq on every call: the system prompt, the history and the retrieved spec passages.

### Staying inside Groq's free-tier limits

The free tier allows about 8,000 tokens per minute, and each search adds about 1,000 tokens of spec text. Without limits, a hard question once ran 9 searches and failed with "413 Request too large". Three safeguards are in `main.py`:

| Safeguard | What it does |
|---|---|
| `MAX_SEARCHES = 3` | After 3 searches for one question, `call_model` calls the plain `llm` (no tools) with `ANSWER_NOW_NOTE` added, so it must answer and say what is missing. `tool_choice="none"` does **not** work: gpt-oss still tries to call the tool and Groq rejects it. |
| `_trim_old_searches()` | Before each LLM call, removes the tool calls and search results of *earlier* questions. Earlier questions and final answers stay, so follow-ups like "that table" still work. The stored history is not changed. |
| `max_retries=6` | On "429 Too Many Requests" the Groq client waits as told and retries, riding out about a minute. The web page shows a friendly message if it still fails. |

### Tool-call workaround

Some Groq models (notably `llama-3.3-70b-versatile`) sometimes write tool calls in Llama's own `<function=NAME{ARGS}>` format. Groq then rejects the reply with a 400 error, code `tool_use_failed`. `call_model` catches that error, parses the text with `_parse_native_tool_call()`, and builds a proper `AIMessage` with `tool_calls` so the graph continues. Any other error is raised again. Keep this in place if you switch models.

## Tool: `search_knowledge_base(query)`

- It wraps `search_articles()`, and its docstring is the description the LLM uses to decide when and how to search. **Its wording changes how the agent behaves.** It currently:
  - lists the topics the loaded spec covers;
  - asks for short, specific queries that use the spec's own field, table and section names;
  - tells the LLM to search again if the results don't answer the question.
- Output format: one `### <document> - page <n>` heading per passage, then the passage text. The heading is what lets the LLM cite pages.
- Each match is logged with its distance (`[TOOL]   match: ... (distance 0.41)`).

## System prompt (`SYSTEM_PROMPT`)

Role: a helper for engineers who prepare card data, keys and certificates and write them to EMV / UnionPay IC cards.

| # | Rule | Why |
|---|---|---|
| 1 | Search before every technical question; search again with spec terms if needed; no search for greetings | Answers must come from the spec. A second search makes up for weak embedding matches |
| 2 | Answer only from search results; say when the spec doesn't cover something | A wrong length, value or format produces bad cards |
| 3 | Copy exact values (field names, byte lengths, hex, b/n/an formats, record numbers) | Engineers copy these into code and config |
| 4 | Cite document and page for every fact | Makes answers checkable |
| 5 | Tables for file/record layouts, numbered steps for procedures | Matches how engineers use the information |
| 6 | Say which reading was chosen when a question is ambiguous, or ask | Many terms (key, certificate, index) mean different things in different contexts |

### When editing the prompt

- Keep rules 2 and 3. They are the safety rules of this assistant.
- When a PDF is added or removed, update the "Currently loaded" sentence **and** the tool docstring.
- Check the effect in `llm_messages.log`: did the model search, with what query, and did it cite pages?
