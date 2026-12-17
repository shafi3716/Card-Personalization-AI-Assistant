# Roadmap

Improvements in rough order of value. Update this file when one is done or the order changes.

## ✅ Done: hybrid search (keyword + meaning)

BM25 keyword search next to Chroma, merged with weighted reciprocal rank fusion, plus `[Continued: Table N ...]` labels on table rows that run onto the next page. Test searches answered went from 5/12 to 11/12, and "What is the UnionPay RID value?" now returns `A000000333` first. Details: [knowledge-base.md](knowledge-base.md#4-search-search_articlesquery-top_ktop_k-hybrid).

## 1. Better tables

Field tables (Field Name / Length / Description / Format) lose their columns. Search now finds the right rows, but the LLM merged Table 3 and Table 4 into one answer table in testing. Options: `pdfplumber` table extraction for table pages, storing each table as one Markdown-table chunk with its title, or a prompt rule to keep tables separate. Most important for file-format questions.

## 2. Section-aware chunks

Record the section number and title (e.g. "6.4 Self-signed Root CA Public Key") in each chunk's metadata, and include it in the tool output, so answers can cite "section 6.4, page 20".

## 4. Relevance cut-off

Drop results above a distance threshold (about 0.65 for this spec, tune it with test questions), so the LLM gets fewer unrelated passages.

## 5. More specifications

Likely next PDFs: EMV Book 2 (security and key management), the other UnionPay IC card spec parts, and internal data preparation docs. For each one, update `SYSTEM_PROMPT` and the tool docstring (see [agent-and-prompt.md](agent-and-prompt.md)).

## 6. Automated tests

`tests/search_eval.py` measures search quality but doesn't fail on its own. Turn it into a `pytest` test with a minimum score (currently 11/12), so search quality can't quietly get worse.

## 7. Stronger embedding model

Try a stronger model (e.g. `bge-small-en-v1.5` or `bge-base-en-v1.5` through `sentence-transformers`) if meaning search is still the weak half. This requires deleting `kb_store/`.
