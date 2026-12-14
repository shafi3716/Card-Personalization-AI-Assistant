# Development

## Setup

1. Install [uv](https://docs.astral.sh/uv/). It installs Python 3.14 itself, based on `.python-version`.
2. Run `uv sync`.
3. Copy `.env.example` to `.env` and paste a Groq key from console.groq.com.
4. Put spec PDFs in `docs/`.
5. Run `uv run uvicorn server:app --reload` and open http://127.0.0.1:8000, or use the terminal chat with `uv run python main.py`. The first run downloads the embedding model (about 80 MB) and indexes the PDFs. Later starts reuse `kb_store/`.

`--reload` restarts the server when a `.py` file changes. That also clears all chat memory.

## Dependencies

| Package | Used for |
|---|---|
| `langgraph` | Agent graph: `StateGraph`, `ToolNode`, `tools_condition` |
| `langchain-core` | Messages and the `@tool` decorator |
| `langchain-groq` | `ChatGroq` LLM client |
| `chromadb` | Vector database and built-in embedding model |
| `pypdf` | PDF text extraction |
| `python-dotenv` | Loading `.env` |
| `fastapi` | Web server and SSE streaming endpoint |
| `uvicorn[standard]` | Runs the FastAPI app |

The page also loads **marked** (Markdown) and **DOMPurify** (HTML sanitizer) from cdn.jsdelivr.net, at pinned versions. Without internet access, answers are shown as plain text.

Add packages with `uv add <name>`, never with plain `pip`, so `pyproject.toml` and `uv.lock` stay in sync.

## Logs

- **Console** (INFO): `[KB]` indexing messages, LLM requests and responses (cut to 300 characters), `[TOOL]` searches with match distances, and `[WORKAROUND]` when the tool-call fix runs.
- **`llm_messages.log`**: every LLM request and response in full, including tool calls and tool results. It is appended to and never cleared, so delete it for a fresh start. It is the main tool for debugging prompt and search behaviour.

## Testing changes

There is no test suite yet. Check changes like this:

- **Syntax:** `uv run python -m py_compile main.py knowledge_base.py`
- **PDF cleaning and chunking:** import `knowledge_base`, call `load_pdf_pages()` and `split_into_chunks()` on a PDF, and print the output. Check that no headers are left, bullets are split, and chunk lengths are sensible.
- **Search quality without the LLM:** call `kb.build_index()`, then `kb.search_articles("<question>")`, and look at the pages and distances. Useful questions for the UnionPay spec:
  - "Who signs the issuer public key and what is written to the card during personalization?" (expect pages 12–16)
  - "Which hash algorithm is used?" (expect page 21)
  - "service identifier for stored-value e-cash" (expect pages 19–20)
  - "What is the UnionPay RID value?" (currently misses `A000000333`; see [knowledge-base.md](knowledge-base.md))
- **Without touching the real index:** point `kb.DOCS_DIR` and `kb.CHROMA_DIR` at a temporary folder before calling `build_index()`.
- **End to end:** run `main.py`, ask the question, and read `llm_messages.log`.
- **Web stream without a browser:**
  ```bash
  curl -N -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
       -d '{"message": "Which hash algorithm is used?", "thread_id": "test-1"}'
  ```
  You should see `event: tool`, `event: sources`, many `event: token` lines, then `event: done`. Use a new `thread_id` for a fresh conversation.
- **Groq limits while testing:** several questions in a row will hit the 8,000-tokens-per-minute limit. Answers then pause for up to a minute (`429` lines in the console) but still arrive.

## Windows notes

- The console defaults to cp1252. `main.py` switches stdout and stderr to UTF-8, and standalone scripts that print spec text must do the same.
- Use `uv run python ...` so the project's `.venv` is used.
