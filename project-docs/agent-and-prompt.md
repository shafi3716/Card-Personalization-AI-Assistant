# Agent, tool and system prompt (`main.py`)

## LLM

- `ChatGroq(model="openai/gpt-oss-120b")` through `langchain-groq`, with `bind_tools(TOOLS)`.
- The API key comes from `GROQ_API_KEY` in `.env`.
- Everything in the conversation is sent to Groq on every call: the system prompt, the history and the retrieved spec passages.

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
