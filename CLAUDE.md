# CLAUDE.md

Card Personalization Helper: a chat assistant that answers questions about card specifications (EMV / UnionPay IC cards) for engineers who build a card personalization system. It finds relevant passages in the spec PDFs in `docs/` with a Chroma vector search, and a Groq-hosted LLM writes the answer from those passages. The agent loop is built with LangGraph. It runs in two ways: a web page that streams answers in real time (FastAPI + SSE), or a terminal chat.

## Commands

```bash
uv sync                      # install dependencies (Python 3.14, see .python-version)
uv run uvicorn server:app --reload   # web UI at http://127.0.0.1:8000 (needs GROQ_API_KEY in .env)
uv run python main.py        # terminal chat instead
uv add <package>             # add a dependency (updates pyproject.toml + uv.lock)
uv run python -m py_compile main.py knowledge_base.py   # quick syntax check
```

Setup: copy `.env.example` to `.env` and set `GROQ_API_KEY`.

## Layout

| Path | What it is |
|---|---|
| `main.py` | Agent: logging, LLM setup, `search_knowledge_base` tool, search limit, `build_agent()`, `SYSTEM_PROMPT`, terminal chat loop |
| `server.py` | FastAPI app: `GET /` serves the page, `POST /chat` streams one answer as SSE events (`tool`, `sources`, `token`, `error`, `done`) |
| `static/index.html` | The chat page: plain HTML/CSS/JS, reads the SSE stream with `fetch`, renders Markdown with marked + DOMPurify (CDN) |
| `knowledge_base.py` | PDF reading and cleaning, chunking with table labels, Chroma index (`build_index`), hybrid search (`search_articles`: meaning + BM25 keywords), LLM message log |
| `tests/search_eval.py` | Search quality check: 12 test searches with known answers, old vs. hybrid search |
| `docs/` | Source spec PDFs. Add a PDF here and restart to index it |
| `kb_store/` | Chroma database, generated (gitignored) |
| `llm_messages.log` | Full log of every LLM request and response, generated (gitignored) |
| `project-docs/` | Detailed project documentation (see below) |

## Rules

- **Answers come only from the specs.** The system prompt forbids answering from memory, because a wrong length, hex value or format produces bad cards. Keep that rule in any prompt change.
- **Increase `INDEX_VERSION` in `knowledge_base.py` after changing how PDFs are read, chunked or labeled** (`_clean_text`, `_find_repeated_lines`, `split_into_chunks`, `_index_pdf`, chunk settings). It is part of each PDF's fingerprint, so everything is re-indexed on the next start. Without it, unchanged PDFs keep their old chunks.
- **Check search quality after any search, chunking or cleaning change:** `uv run python tests/search_eval.py` (no LLM calls). It currently answers 11/12 test searches; don't merge a change that lowers it.
- **New spec PDF:** also add it to the "Currently loaded" text in `SYSTEM_PROMPT` and to the `search_knowledge_base` docstring in `main.py`.
- **Confidential content:** the PDFs are marked "UPI Confidential", and the matching passages are sent to Groq with every question. Never commit `docs/*.pdf` to a public repository.
- **Code style:** this is a learning project. Keep the plain-English block comments that explain *why*, and the `# ----` section banners. Prefer simple code over clever code.
- **Groq free tier = about 8,000 tokens per minute.** That is why the agent stops after `MAX_SEARCHES` (3) searches per question, drops older questions' search results before each LLM call (`_trim_old_searches`), and retries 429 errors (`max_retries=6`). Keep these unless moving to a paid tier.
- **The web server listens on 127.0.0.1 only.** The specs are confidential; don't expose it on the network without access control.
- **Windows:** the project runs on Windows. `main.py` sets stdout to UTF-8, and scripts that print PDF text must do the same (`sys.stdout.reconfigure(encoding="utf-8")`).
- **Never commit** `.env`, `kb_store/` or `llm_messages.log`.
- **Git:** work and commit on `develop`; `main` changes only through a merge request from `develop`. Never add `Co-Authored-By` lines or any other AI attribution to commit messages or merge request descriptions. Details: [project-docs/git-workflow.md](project-docs/git-workflow.md).

## Detailed docs (read the one that matches the task)

- [project-docs/architecture.md](project-docs/architecture.md): how a question flows through the graph, tool and LLM
- [project-docs/knowledge-base.md](project-docs/knowledge-base.md): PDF cleaning, chunking, Chroma index, search quality and known weaknesses
- [project-docs/agent-and-prompt.md](project-docs/agent-and-prompt.md): LLM setup, the tool, the system prompt rules and the Groq tool-call workaround
- [project-docs/development.md](project-docs/development.md): setup, running, testing changes, debugging with the logs
- [project-docs/git-workflow.md](project-docs/git-workflow.md): branches, commits, merge requests, what never to commit
- [project-docs/roadmap.md](project-docs/roadmap.md): planned improvements and their order
