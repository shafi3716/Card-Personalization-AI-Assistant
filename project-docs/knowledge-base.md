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
- Metadata: `title` ("<file stem> - page <n>"), `source` (file name), `page`, `fingerprint` (`v<INDEX_VERSION>-<modified time>-<size>`)
- The collection uses **cosine** distance.
- **Table labels:** spec tables often start at the bottom of one page and continue on the next, where the rows have no title. `_index_pdf` remembers the last table title (`TABLE_TITLE_PATTERN`) and puts it in front of chunks that continue that table, e.g. `[Continued: Table 3 Unsigned Root CA Public Key Output Extension] Field Name ...`. A table continues onto the next page only if that page starts with the "Field Name" header row.
- On each start:
  - a PDF with the same fingerprint is skipped;
  - a changed PDF has its chunks deleted and is re-indexed;
  - chunks of PDFs no longer in `docs/` are deleted.
- A PDF that fails to read is logged and skipped, so one broken file can't stop the agent.

> **After changing the cleaning, chunking or labeling code, increase `INDEX_VERSION`.** It is part of the fingerprint, so every PDF is re-indexed on the next start. Without that, unchanged PDFs keep their old chunks.

### 4. Search: `search_articles(query, top_k=TOP_K)`: hybrid

Two searches run, and their rankings are merged:

| Search | Good at | How |
|---|---|---|
| **Meaning** (`_meaning_search`) | Questions worded differently from the spec ("who signs the issuer key?") | Chroma vectors, top `CANDIDATES_PER_SEARCH` (20) |
| **Keyword** (`_keyword_search`) | Exact names and values: `RID`, `A000000333`, "Table 3", field names | BM25 (`rank-bm25`) over all chunks, kept in memory and rebuilt after `build_index()` |

**Keyword terms** (`_words`): lowercase words and numbers, minus `STOP_WORDS` ("what", "are", "the" …), with simple plurals made singular ("fields" → "field"), **plus pairs of neighbouring words** (`table_3`, `output_extension`). In a spec where "root", "public" and "key" are in almost every chunk, the pairs are what pick out the right table or section.

**Merging** uses reciprocal rank fusion: each search gives a chunk `weight / (RRF_K + rank)` points (`RRF_K` = 60). Keyword search has weight 1.5 (`KEYWORD_WEIGHT`), meaning search 1.0, chosen with `tests/search_eval.py`:

| Setting | Test searches answered (top 5) |
|---|---|
| Meaning only (the old search) | 5 / 12 |
| Keyword only | 8 / 10 * |
| Both, equal weight | 7 / 10 * |
| **Both, keyword × 1.5 (current)** | **11 / 12** |

\* measured before the two follow-up searches were added to the test.

Each result has `title`, `content`, `source`, `page`, `found_by` ("meaning", "keyword" or "meaning+keyword") and `distance` (meaning-search distance; lower = closer; `None` if only the keyword search found it). Search always returns `top_k` results, even when none is relevant; the system prompt tells the LLM to ignore unrelated passages.

## Current contents

| PDF | Pages kept | Chunks |
|---|---|---|
| Part VII UnionPay IC Card Debit/Credit Application Root CA Public Key Authentication Specification (v2021) | 36 of 37 | 86 |

## Known weaknesses

- **Vague questions about a table:** "What is the format of the Root CA public key certificate data?" still misses Table 4's rows. The agent usually recovers on its next search ("Table 4 Data of Root CA public key certificate" finds them); the tool docstring tells it to search for tables by number and title.
- **Tables are flattened**, so the LLM has to rebuild columns from the text. In testing, it found the rows of Tables 3 and 4 but merged them into one table in its answer. See roadmap item "Better tables".
- **The keyword weight was tuned on 12 test searches.** Add test cases to `tests/search_eval.py` when you find bad results, and re-check the weight when more PDFs are added.
- **Chunks don't record their section**: the section number (e.g. 6.4) appears only if it is in the chunk's text.

## Embedding model

This is Chroma's default `all-MiniLM-L6-v2` (ONNX, about 80 MB), downloaded once to `~/.cache/chroma/onnx_models/`. It runs locally, so building the index sends nothing to the internet. Changing the model means deleting `kb_store/`, because vectors from different models can't be mixed.
