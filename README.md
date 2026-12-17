# Card Personalization AI Assistant

A chat assistant for engineers who build **card personalization systems**: the software that prepares keys, certificates and card data and writes them to EMV / UnionPay IC cards.

Ask a question in plain English. The assistant searches the card specification PDFs, streams its answer live, and cites the pages it used. It answers **only from the specifications**: if the specs don't cover something, it says so instead of guessing, because a wrong length, hex value or format produces bad cards.

![Start screen of the Card Personalization assistant](assets/screenshots/card-spec-agent.jpg)

## Screenshots

**Answers with tables and page references.** The assistant searches the specs (here three times, reviewing 15 passages) and lays out field definitions as tables.

![An answer showing hash algorithm fields as a table](assets/screenshots/card-spec-agent-answer.jpg)

**Honest about gaps, with sources.** Each answer says what the specs did not cover, and lists the pages it searched.

![End of an answer with "What the search results do not cover" and page source chips](assets/screenshots/card-spec-agent-sources.jpg)

## Features

- **Real-time streaming:** answers appear word by word over Server-Sent Events, with live "Searching…" steps.
- **Hybrid search:** meaning-based vector search (Chroma) combined with BM25 keyword search, so both "who signs the issuer key?" and exact terms like `RID`, `Table 4` or `A000000333` find the right passages.
- **Built for spec PDFs:** removes repeated page headers, keeps bullet lists apart, and labels table rows that continue onto the next page with their table's title.
- **Cites its sources:** every fact comes with a document and page, and the pages searched are shown under each answer.
- **Answers only from the specs:** a strict system prompt, a limit of 3 searches per question, and an explicit list of what the specs didn't cover.
- **Polished web UI:** light and dark themes, Markdown tables, copy button, works on small screens.

## How it works

```
docs/*.pdf ──► read, clean, chunk ──► Chroma (vectors) + BM25 (keywords)
                                              ▲
question ──► LangGraph agent ──► search tool ─┘
                  │
                  ▼
             Groq LLM ──► answer streamed to the browser (SSE)
```

1. At startup, the PDFs in `docs/` are split into small passages and indexed. Unchanged PDFs are skipped on later starts.
2. For each question, a LangGraph agent decides what to search for, runs up to 3 searches and reads the matching passages.
3. The LLM writes the answer from those passages, and FastAPI streams it to the page as it is generated.

## Tech stack

| Part | Technology |
|---|---|
| Agent | [LangGraph](https://github.com/langchain-ai/langgraph), LangChain |
| LLM | GPT-OSS 120B on [Groq](https://groq.com) |
| Vector search | [Chroma](https://www.trychroma.com) with `all-MiniLM-L6-v2` embeddings |
| Keyword search | BM25 (`rank-bm25`) |
| PDF reading | `pypdf` |
| Web server | FastAPI + Uvicorn, Server-Sent Events |
| Front end | Plain HTML, CSS and JavaScript, `marked` + `DOMPurify` |
| Tooling | Python 3.14, [uv](https://docs.astral.sh/uv/) |

## Getting started

```bash
git clone https://github.com/shafi3716/Card-Personalization-AI-Assistant.git
cd Card-Personalization-AI-Assistant
git checkout develop
uv sync
```

1. Copy `.env.example` to `.env` and add a Groq API key from [console.groq.com](https://console.groq.com).
2. Put your specification PDFs in the `docs/` folder. They are not included in this repository because they are licensed, confidential documents.
3. Start the web app:

   ```bash
   uv run uvicorn server:app --reload
   ```

   Open http://127.0.0.1:8000. The first start downloads the embedding model (about 80 MB) and indexes the PDFs.

Prefer the terminal? Run `uv run python main.py` instead.

## Project structure

| Path | What it is |
|---|---|
| `main.py` | The agent: LLM setup, search tool, system prompt, terminal chat |
| `server.py` | FastAPI app: the page, document list and streaming `/chat` endpoint |
| `static/index.html` | The chat page |
| `knowledge_base.py` | PDF reading, chunking, indexing and hybrid search |
| `tests/search_eval.py` | Search quality check with known answers (no LLM calls) |
| `project-docs/` | Detailed documentation: architecture, knowledge base, prompt, development, roadmap |

## Notes

- The server only listens on `127.0.0.1`, because the indexed specifications are confidential.
- On Groq's free tier (about 8,000 tokens per minute), several questions in a row can pause for up to a minute while the rate limit resets.
- Planned next: better table extraction, section-aware citations and more specifications. See [project-docs/roadmap.md](project-docs/roadmap.md).
