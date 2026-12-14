# ---------------------------------------------------------------------------
# knowledge_base.py
#
# The agent's "library": everything it can read before answering a question.
# It is built from every *.pdf in the docs/ folder (card specifications).
# Each PDF is read page by page and cut into small chunks.
#
# All chunks are stored in a Chroma vector database (kb_store/). Chroma turns
# each text into a vector (a list of numbers describing its MEANING), so a
# question like "who signs the issuer key?" can find "Root CA uses its own
# Private Key to perform digital signature for Issuer Public Key" even though
# the words differ.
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

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent

# Put your PDF files in this folder.
DOCS_DIR = BASE_DIR / "docs"

# Chroma saves its database here, so PDFs are only processed again when they
# change (not on every start).
CHROMA_DIR = BASE_DIR / "kb_store"
COLLECTION_NAME = "knowledge_base"

# Chunking settings: each chunk is about CHUNK_SIZE characters, and the end of
# one chunk is repeated (CHUNK_OVERLAP characters) at the start of the next so
# a fact split across a boundary is still found whole in one of them.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# How many results search_articles() returns to the LLM. Specifications spread
# one topic over several paragraphs and tables, so we return a few more.
TOP_K = 5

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
    """A cheap 'has this file changed?' marker: last-modified time + size."""
    stat = pdf_path.stat()
    return f"{stat.st_mtime_ns}-{stat.st_size}"


def _index_pdf(collection, pdf_path: Path) -> int:
    """Read one PDF, chunk it, and add the chunks to Chroma. Returns chunk count."""
    source = pdf_path.name
    fingerprint = _fingerprint(pdf_path)

    ids, documents, metadatas = [], [], []
    for page_number, page_text in load_pdf_pages(pdf_path):
        for n, chunk in enumerate(split_into_chunks(page_text)):
            ids.append(f"{source}:p{page_number}:c{n}")
            documents.append(chunk)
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

    logger.info(f"[KB] Knowledge base ready: {collection.count()} item(s) in {CHROMA_DIR.name}/")


# ---------------------------------------------------------------------------
# STEP 4: SEARCH
# ---------------------------------------------------------------------------
def search_articles(query: str, top_k: int = TOP_K) -> list[dict]:
    """
    Find the items whose MEANING is closest to the query.
    Returns up to top_k dicts: {"title", "content", "source", "distance"}.
    A smaller distance means a closer match.
    """
    collection = _get_collection()
    count = collection.count()
    if count == 0:
        return []

    results = collection.query(query_texts=[query], n_results=min(top_k, count))

    # Chroma returns one list per query; we sent one query, so take [0]
    return [
        {
            "title": meta["title"],
            "content": doc,
            "source": meta["source"],
            "distance": round(dist, 3),
        }
        for doc, meta, dist in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        )
    ]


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
