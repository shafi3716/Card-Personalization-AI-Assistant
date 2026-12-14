# Knowledge base (`knowledge_base.py`)

The knowledge base is built only from the PDFs in `docs/`. There are no hand-written articles; `STATIC_ARTICLES` was removed.

## Pipeline

```
PDF ─► load_pdf_pages ─► split_into_chunks ─► Chroma collection "knowledge_base" in kb_store/
       (pypdf + cleaning)  (~800 chars, overlap)      (embedded with all-MiniLM-L6-v2)
```

### 1. Reading and cleaning: `load_pdf_pages()`, `_clean_text()`

Spec PDFs need clean-up before chunking. Each step fixes a problem found in the UnionPay Part VII PDF:

| Problem | Fix |
|---|---|
| The title and "UPI Confidential 12" repeat on every page | `_find_repeated_lines()` finds lines that appear in the top 4 or bottom 2 lines of at least half the pages, and removes them. `_normalize_line()` hides page numbers, including roman numerals (`i`, `ii`) on the contents pages. |
| Bullets come out as private-use Unicode (`U+F09F`) | Replaced with `•` |
| Words split by a hyphen at a line break | Rejoined. Side effect: "self-\nsigned" becomes "selfsigned" |
| Contents rows of dots ("REFERENCES ....... 3") | Removed |
| "THIS PAGE IS INTENTIONALLY LEFT BLANK" | Pages under `MIN_PAGE_CHARS` (60) are skipped |
| Scanned PDFs with no text | Warning logged, PDF skipped (OCR is not supported) |

Tables come out as flat text ("Field Name Length (bytes) Description Format Record head 1 Hexadecimal '20' b ..."). That is readable for the LLM but loses the column structure.

### 2. Chunking: `split_into_chunks()`

- Splits after `.` `!` `?` `;` and before each `•` bullet.
- Joins sentences into chunks of up to `CHUNK_SIZE` (800) characters, and repeats up to `CHUNK_OVERLAP` (150) characters of sentences at the start of the next chunk.
- Sentences longer than `CHUNK_SIZE` are hard-cut.
- Chunks never cross a page boundary, so every chunk has an exact page to cite.
- 800 characters stays below the embedding model's 256-token input limit. Larger chunks would be silently cut off when embedded.

### 3. Indexing: `build_index()`, `_index_pdf()`

- Chunk id: `<file name>:p<page>:c<n>`
- Metadata: `title` ("<file stem> - page <n>"), `source` (file name), `page`, `fingerprint` (modified time + size)
- The collection uses **cosine** distance.
- On each start:
  - a PDF with the same fingerprint is skipped;
  - a changed PDF has its chunks deleted and is re-indexed;
  - chunks of PDFs no longer in `docs/` are deleted.
- A PDF that fails to read is logged and skipped, so one broken file can't stop the agent.

> **Gotcha:** the fingerprint only notices changes to the PDF *file*. After changing the cleaning or chunking code, delete `kb_store/` to rebuild everything.

### 4. Search: `search_articles(query, top_k=TOP_K)`

Returns up to `TOP_K` (5) dicts with `title`, `content`, `source` and `distance`. Lower distance means a closer match. On this spec, good matches are about 0.3–0.5 and weak ones 0.55 or more. Search always returns `top_k` results, even when none is relevant; the system prompt tells the LLM to ignore unrelated passages.

## Current contents

| PDF | Pages kept | Chunks |
|---|---|---|
| Part VII UnionPay IC Card Debit/Credit Application Root CA Public Key Authentication Specification (v2021) | 36 of 37 | 86 |

## Known weaknesses

- **Abbreviations and hex values:** the small embedding model handles them poorly. "What is the UnionPay RID value?" misses the chunks containing `A000000333`, while "registered application provider identifier RID" finds them. The tool docstring tells the LLM to search again with the spec's own terms. The real fix is hybrid search (see [roadmap.md](roadmap.md)).
- **Tables are flattened**, so the LLM has to rebuild columns from the text.
- **Chunks don't record their section**: the section number (e.g. 6.4) appears only if it is in the chunk's text.

## Embedding model

This is Chroma's default `all-MiniLM-L6-v2` (ONNX, about 80 MB), downloaded once to `~/.cache/chroma/onnx_models/`. It runs locally, so building the index sends nothing to the internet. Changing the model means deleting `kb_store/`, because vectors from different models can't be mixed.
