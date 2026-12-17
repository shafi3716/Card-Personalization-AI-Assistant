# ---------------------------------------------------------------------------
# knowledge_base.py
#
# The agent's "library": everything it can read before answering a question.
# It is built from every *.pdf in the docs/ folder (card specifications).
# Each PDF is read page by page and cut into small chunks.
#
# All chunks are stored in a Chroma vector database (kb_store/).
#
# Search is HYBRID - two searches whose rankings are merged:
#   - Meaning search (Chroma vectors): "who signs the issuer key?" finds
#     "Root CA uses its own Private Key to perform digital signature for
#     Issuer Public Key" even though the words differ.
#   - Keyword search (BM25): exact terms that meaning search handles badly,
#     like "RID", "Table 3", field names and hex values such as A000000333.
#
# Flow:  build_index() at startup  ->  search_articles(query) for each question
# ---------------------------------------------------------------------------

import re
import json
import logging
from datetime import datetime
from pathlib import Path

import chromadb
from chromadb.config import Settings
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent

# Put your PDF files in this folder.
DOCS_DIR = BASE_DIR / "docs"

# Chroma saves its database here, so PDFs are only processed again when they
# change (not on every start).
CHROMA_DIR = BASE_DIR / "kb_store"
COLLECTION_NAME = "knowledge_base"

# Increase this number whenever you change how PDFs are cleaned or chunked.
# It is part of each PDF's stored fingerprint, so on the next start every PDF
# is re-indexed automatically (no need to delete kb_store/ by hand).
INDEX_VERSION = 3

# Chunking settings: each chunk is about CHUNK_SIZE characters, and the end of
# one chunk is repeated (CHUNK_OVERLAP characters) at the start of the next so
# a fact split across a boundary is still found whole in one of them.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# How many results search_articles() returns to the LLM. Specifications spread
# one topic over several paragraphs and tables, so we return a few more.
TOP_K = 5

# Hybrid search: each of the two searches suggests this many candidates, and
# the merged ranking is cut down to TOP_K. RRF_K is the usual constant of
# "reciprocal rank fusion" (see search_articles); 60 is the standard value.
CANDIDATES_PER_SEARCH = 20
RRF_K = 60

# How much each search counts when merging. Keyword search counts 1.5x: in
# tests (tests/search_eval.py) meaning search alone found 5/10 answers,
# keyword alone 8/10, equal weights 7/10, and keyword x1.5 found 9/10.
# Specs are full of exact names and values, which keyword search is good at;
# meaning search still rescues questions worded differently from the spec.
MEANING_WEIGHT = 1.0
KEYWORD_WEIGHT = 1.5

# Pages shorter than this (after cleaning) are skipped, e.g.
# "THIS PAGE IS INTENTIONALLY LEFT BLANK."
MIN_PAGE_CHARS = 60

# The LLM message log is written next to this file. Every request sent to the
# LLM and every response it returns is appended here in full (no truncation),
# so you can read the whole conversation after the program exits.
LLM_LOG_FILE = BASE_DIR / "llm_messages.log"

# ---------------------------------------------------------------------------
# STEP 1: READ TEXT FROM A PDF
# ---------------------------------------------------------------------------
def _normalize_line(line: str) -> str:
    """Hide page numbers so "Confidential 12", "Confidential 13" and
    "Confidential ii" (roman numerals on contents pages) all look the same."""
    line = re.sub(r"\b[ivxlc]+$", "#", line.strip())
    return re.sub(r"\d+", "#", line)


def _find_repeated_lines(raw_pages: list[str]) -> set[str]:
    """
    Find header/footer lines: lines that appear at the top or bottom of at
    least half of the pages, e.g. the document title and "UPI Confidential 12".
    """
    if len(raw_pages) < 3:
        return set()
    counts: dict[str, int] = {}
    for text in raw_pages:
        lines = [l for l in text.splitlines() if l.strip()]
        edge_lines = {_normalize_line(l) for l in lines[:4] + lines[-2:]}
        for line in edge_lines:
            counts[line] = counts.get(line, 0) + 1
    return {line for line, n in counts.items() if n >= len(raw_pages) / 2}


def _clean_text(text: str, repeated_lines: set[str] = frozenset()) -> str:
    """Tidy up text extracted from a PDF."""
    # Drop header/footer lines repeated on every page
    lines = [l for l in text.splitlines() if _normalize_line(l) not in repeated_lines]
    text = "\n".join(lines)
    # Words broken across lines with a hyphen: "engi-\nneer" -> "engineer"
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    # Bullet symbols from PDF symbol fonts (Unicode "private use" characters)
    # become a normal bullet, so list items stay separate
    text = re.sub(r"[-]", " • ", text)
    # Table-of-contents dot leaders: "REFERENCES ........ 3" -> "REFERENCES 3"
    text = re.sub(r"\.{4,}", " ", text)
    # Collapse newlines, tabs and repeated spaces into single spaces
    return re.sub(r"\s+", " ", text).strip()


def load_pdf_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Return [(page_number, text), ...] for every page that has real text."""
    reader = PdfReader(pdf_path)
    raw_pages = [page.extract_text() or "" for page in reader.pages]
    repeated = _find_repeated_lines(raw_pages)

    pages = []
    for page_number, raw in enumerate(raw_pages, start=1):
        text = _clean_text(raw, repeated)
        if len(text) >= MIN_PAGE_CHARS:
            pages.append((page_number, text))
    return pages


# ---------------------------------------------------------------------------
# STEP 2: SPLIT TEXT INTO CHUNKS
# ---------------------------------------------------------------------------
def split_into_chunks(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Cut text into chunks of about `size` characters, breaking between
    sentences. The last sentences of each chunk (up to `overlap` characters)
    are repeated at the start of the next chunk.
    """
    # Split after ". ", "! ", "? " or "; ", and before each "• " bullet (spec
    # lists often end items with ";" instead of "."). Pieces longer than
    # `size` are cut so no chunk grows too big.
    sentences = []
    for sentence in re.split(r"(?<=[.!?;])\s+|\s+(?=• )", text):
        while len(sentence) > size:
            sentences.append(sentence[:size])
            sentence = sentence[size - overlap:]
        if sentence:
            sentences.append(sentence)

    chunks = []
    current: list[str] = []
    for sentence in sentences:
        if current and len(" ".join(current + [sentence])) > size:
            chunks.append(" ".join(current))
            # Keep the last few sentences as the overlap for the next chunk
            tail: list[str] = []
            for s in reversed(current):
                if len(" ".join([s] + tail)) > overlap:
                    break
                tail.insert(0, s)
            current = tail
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


# ---------------------------------------------------------------------------
# STEP 3: STORE CHUNKS IN CHROMA
# ---------------------------------------------------------------------------
_collection = None


def _get_collection():
    """Open (or create) the Chroma collection. Done once, then reused."""
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        # "cosine" compares the direction of vectors, i.e. how similar in
        # meaning two texts are. Distance 0 = same meaning, higher = less related.
        _collection = client.get_or_create_collection(
            COLLECTION_NAME,
            configuration={"hnsw": {"space": "cosine"}},
        )
    return _collection


def _fingerprint(pdf_path: Path) -> str:
    """
    A cheap 'must this PDF be (re)indexed?' marker: the index version plus
    the file's last-modified time and size.
    """
    stat = pdf_path.stat()
    return f"v{INDEX_VERSION}-{stat.st_mtime_ns}-{stat.st_size}"


# A table title in spec text, e.g. "Table 3 Unsigned Root CA Public Key Output
# Extension". It must start with a capital letter after the number, so
# references like "(please refer to Table 4)." don't count as titles. The
# title ends at the table's header row ("Field Name ...") or the end of text.
TABLE_TITLE_PATTERN = re.compile(r"Table (\d+) ([A-Z][^.;:()]*?)(?= Field Name| Table \d+ |$)")


def _table_titles(text: str) -> list[str]:
    """All table titles in the text, in order, shortened to 10 words."""
    return [
        f"Table {number} " + " ".join(title.split()[:10])
        for number, title in TABLE_TITLE_PATTERN.findall(text)
    ]


def _index_pdf(collection, pdf_path: Path) -> int:
    """Read one PDF, chunk it, and add the chunks to Chroma. Returns chunk count."""
    source = pdf_path.name
    fingerprint = _fingerprint(pdf_path)

    # Tables often start at the bottom of one page and continue on the next,
    # where the rows have no title. We remember the last table title we saw
    # and put it in front of chunks that continue that table, e.g.
    #   "[Continued: Table 3 Unsigned Root CA Public Key Output Extension] Field Name ..."
    # so both searches can connect the rows to the table they belong to.
    current_table = None

    ids, documents, metadatas = [], [], []
    for page_number, page_text in load_pdf_pages(pdf_path):
        # A continued table page starts with the table's header row
        if not page_text.startswith("Field Name"):
            current_table = None

        for n, chunk in enumerate(split_into_chunks(page_text)):
            text = chunk
            titles = _table_titles(chunk)
            starts_new_table = bool(titles) and chunk.find("Table ") < 100
            if current_table and current_table not in chunk and not starts_new_table:
                text = f"[Continued: {current_table}] {chunk}"
            if titles:
                current_table = titles[-1]

            ids.append(f"{source}:p{page_number}:c{n}")
            documents.append(text)
            metadatas.append({
                "title": f"{pdf_path.stem} - page {page_number}",
                "source": source,
                "page": page_number,
                "fingerprint": fingerprint,
            })

    if not documents:
        logger.warning(f"[KB] {source}: no text found (scanned image PDF?) - skipped")
        return 0

    # Chroma turns each document into a vector here (this is the slow part)
    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    return len(documents)


def build_index() -> None:
    """
    Bring the Chroma database up to date with docs/*.pdf.
    Call once at startup. Unchanged PDFs are skipped, changed PDFs are
    re-indexed, and chunks of deleted PDFs are removed.
    """
    global _keyword_index
    collection = _get_collection()
    DOCS_DIR.mkdir(exist_ok=True)

    # --- which PDFs are already stored, and in which version? ---
    stored = collection.get(include=["metadatas"])
    stored_fingerprints = {m["source"]: m["fingerprint"] for m in stored["metadatas"]}

    pdf_files = {p.name: p for p in sorted(DOCS_DIR.glob("*.pdf"))}

    # PDFs that were deleted from docs/ -> remove their chunks
    for source in stored_fingerprints.keys() - pdf_files.keys():
        collection.delete(where={"source": source})
        logger.info(f"[KB] {source}: removed (file no longer in docs/)")

    # New or changed PDFs -> (re)index them
    for source, pdf_path in pdf_files.items():
        if stored_fingerprints.get(source) == _fingerprint(pdf_path):
            logger.info(f"[KB] {source}: unchanged - using stored chunks")
            continue
        if source in stored_fingerprints:
            collection.delete(where={"source": source})
        try:
            count = _index_pdf(collection, pdf_path)
            logger.info(f"[KB] {source}: indexed {count} chunk(s)")
        except Exception as exc:  # a broken PDF shouldn't stop the agent
            logger.error(f"[KB] {source}: could not read PDF - {exc}")

    _keyword_index = None  # chunks may have changed: rebuild on next search
    logger.info(f"[KB] Knowledge base ready: {collection.count()} item(s) in {CHROMA_DIR.name}/")


def list_documents() -> list[dict]:
    """
    Summary of what is indexed, for the web page's sidebar:
    [{"name": file name without .pdf, "pages": pages with text, "chunks": n}]
    """
    stored = _get_collection().get(include=["metadatas"])
    documents: dict[str, dict] = {}
    for meta in stored["metadatas"]:
        doc = documents.setdefault(meta["source"], {"pages": set(), "chunks": 0})
        doc["pages"].add(meta.get("page"))
        doc["chunks"] += 1
    return [
        {"name": Path(source).stem, "pages": len(d["pages"]), "chunks": d["chunks"]}
        for source, d in sorted(documents.items())
    ]


# ---------------------------------------------------------------------------
# STEP 4: SEARCH (hybrid: meaning + keywords)
# ---------------------------------------------------------------------------
# Words that say nothing about the topic. Left in, a question word like
# "what" or "are" would count as much as a real term.
STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "do", "does",
    "did", "of", "in", "on", "at", "to", "for", "and", "or", "by", "with",
    "from", "as", "it", "its", "this", "that", "these", "those", "what",
    "which", "who", "whom", "how", "when", "where", "why", "there", "can",
    "shall", "should", "will", "me", "i", "you", "about", "please", "tell",
    "show", "give", "used", "use",
}


def _words(text: str) -> list[str]:
    """
    Turn text into search terms for the keyword index:
      1. lowercase words and numbers ("‘A000000333’" -> "a000000333")
      2. drop stop words
      3. simple plurals to singular ("fields" -> "field", "keys" -> "key")
      4. add each pair of neighbouring words ("table_3", "output_extension").
         Pairs are much rarer than single words in a spec where "root",
         "public" and "key" are everywhere, so they pick out the right table
         or section.
    """
    words = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOP_WORDS:
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.append(word)
    pairs = [f"{a}_{b}" for a, b in zip(words, words[1:])]
    return words + pairs


# The keyword index lives in memory. It is built from all chunks in Chroma
# on the first search (a fraction of a second for a few hundred chunks).
_keyword_index = None


def _get_keyword_index() -> dict:
    """Return {"bm25", "ids", "chunks"}; build it first if needed."""
    global _keyword_index
    if _keyword_index is None:
        stored = _get_collection().get(include=["documents", "metadatas"])
        _keyword_index = {
            "ids": stored["ids"],
            # id -> (text, metadata), used to build search results
            "chunks": dict(zip(stored["ids"], zip(stored["documents"], stored["metadatas"]))),
            # BM25 scores a chunk higher when it contains the query's words,
            # especially rare words (like "rid" or "a000000333") and when
            # they appear several times.
            "bm25": BM25Okapi([_words(doc) for doc in stored["documents"]]) if stored["ids"] else None,
        }
    return _keyword_index


def _meaning_search(query: str, n: int) -> tuple[list[str], dict[str, float]]:
    """Chroma vector search. Returns (ids best first, {id: distance})."""
    collection = _get_collection()
    results = collection.query(query_texts=[query], n_results=min(n, collection.count()))
    ids = results["ids"][0]
    return ids, dict(zip(ids, results["distances"][0]))


def _keyword_search(query: str, n: int) -> list[str]:
    """BM25 keyword search. Returns ids best first (only chunks with a match)."""
    index = _get_keyword_index()
    if index["bm25"] is None:
        return []
    scores = index["bm25"].get_scores(_words(query))
    best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
    return [index["ids"][i] for i in best if scores[i] > 0]


def search_articles(query: str, top_k: int = TOP_K) -> list[dict]:
    """
    Find the chunks that best answer the query, using both searches.

    The two rankings are merged with Reciprocal Rank Fusion (RRF): a chunk
    gets weight / (RRF_K + rank) points from each search that found it
    (rank 1 = best). Chunks that both searches rank high come first; a chunk
    that only one search found can still make the list if it ranked high
    there. Ranks are used instead of raw scores because the two searches
    score on completely different scales.

    Returns up to top_k dicts: {"title", "content", "source", "page",
    "found_by", "distance"}. distance is the meaning-search distance (lower
    = closer), or None if only the keyword search found the chunk.
    """
    if _get_collection().count() == 0:
        return []

    meaning_ids, distances = _meaning_search(query, CANDIDATES_PER_SEARCH)
    keyword_ids = _keyword_search(query, CANDIDATES_PER_SEARCH)

    scores: dict[str, float] = {}
    for weight, ranking in ((MEANING_WEIGHT, meaning_ids), (KEYWORD_WEIGHT, keyword_ids)):
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (RRF_K + rank)

    best_ids = sorted(scores, key=scores.get, reverse=True)[:top_k]

    chunks = _get_keyword_index()["chunks"]
    results = []
    for chunk_id in best_ids:
        text, meta = chunks[chunk_id]
        found_by = [name for name, ranking in (("meaning", meaning_ids), ("keyword", keyword_ids))
                    if chunk_id in ranking]
        distance = distances.get(chunk_id)
        results.append({
            "title": meta["title"],
            "content": text,
            "source": meta["source"],
            "page": meta.get("page"),
            "found_by": "+".join(found_by),
            "distance": round(distance, 3) if distance is not None else None,
        })
    return results


# ---------------------------------------------------------------------------
# LLM MESSAGE LOG
# ---------------------------------------------------------------------------
def write_llm_message_log(direction: str, messages: list) -> None:
    """
    Append LLM messages to LLM_LOG_FILE.

    direction: "REQUEST" (messages sent to the LLM) or "RESPONSE" (what it returned).
    messages : a list of LangChain message objects (SystemMessage, HumanMessage,
               AIMessage, ToolMessage).
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = ["=" * 70, f"{timestamp}  LLM {direction}", "=" * 70]

    for i, msg in enumerate(messages):
        role = type(msg).__name__  # e.g. "HumanMessage", "AIMessage"
        lines.append(f"[{i}] {role}:")
        lines.append(str(msg.content or "(empty)"))

        # AI messages may ask to call a tool instead of (or as well as) replying
        for tc in getattr(msg, "tool_calls", None) or []:
            lines.append(f"    -> tool call: {tc['name']}({json.dumps(tc['args'])})")

        # Tool messages carry the id of the tool call they answer
        tool_call_id = getattr(msg, "tool_call_id", None)
        if tool_call_id:
            lines.append(f"    (answer to tool call id: {tool_call_id})")

        lines.append("-" * 70)

    with LLM_LOG_FILE.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n\n")
