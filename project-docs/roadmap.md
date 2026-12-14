# Roadmap

Improvements in rough order of value. Update this file when one is done or the order changes.

## 1. Hybrid search (keyword + meaning)

**Problem:** exact terms like `RID`, `A000000333`, tag numbers and field names rank poorly with the embedding model alone.

**Plan:** run a keyword search (BM25, e.g. the `rank-bm25` package, over the same chunks) next to the Chroma search, and merge the two lists with reciprocal rank fusion. Only `search_articles()` changes.

**Done when:** "What is the UnionPay RID value?" returns a chunk containing `A000000333`.

## 2. Section-aware chunks

Record the section number and title (e.g. "6.4 Self-signed Root CA Public Key") in each chunk's metadata, and include it in the tool output, so answers can cite "section 6.4, page 20".

## 3. Better tables

Field tables (Field Name / Length / Description / Format) lose their columns. Options: `pdfplumber` table extraction for table pages, or prompting the LLM to rebuild them. Most important for file-format questions.

## 4. Relevance cut-off

Drop results above a distance threshold (about 0.65 for this spec, tune it with test questions), so the LLM gets fewer unrelated passages.

## 5. More specifications

Likely next PDFs: EMV Book 2 (security and key management), the other UnionPay IC card spec parts, and internal data preparation docs. For each one, update `SYSTEM_PROMPT` and the tool docstring (see [agent-and-prompt.md](agent-and-prompt.md)).

## 6. Automated tests

Turn the search checks in [development.md](development.md) into a `pytest` file that asserts the expected page for each question, so search quality can't quietly get worse.

## 7. Stronger embedding model

Try a stronger model (e.g. `bge-small-en-v1.5` or `bge-base-en-v1.5` through `sentence-transformers`) if hybrid search isn't enough. This requires deleting `kb_store/`.
