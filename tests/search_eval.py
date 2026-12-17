# ---------------------------------------------------------------------------
# tests/search_eval.py
#
# Measures search quality: for each test question, is a page that answers it
# in the top 5 results, and at which rank? Run it before and after changing
# search, chunking or PDF cleaning to see if things got better or worse.
#
#   uv run python tests/search_eval.py
#
# The questions and pages are for the UnionPay Part VII specification
# (docs/Part VII UnionPay ... Technical Specification.pdf). Uses the real
# index in kb_store/ (built first if needed). No LLM calls.
# ---------------------------------------------------------------------------

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import knowledge_base as kb  # noqa: E402

# (question, text that a chunk answering it must contain)
CASES = [
    ("What is the format of the Root CA public key certificate data?",
     "Record head 1 Hexadecimal ‘21’"),          # first row of Table 4
    ("What fields are in the Unsigned Root CA Public Key Output Extension (Table 3)?",
     "Record head 1 Hexadecimal ‘20’"),          # first row of Table 3
    ("What is the UnionPay RID value?", "A000000333"),
    ("What is the record head value in the Root CA public key output extension?",
     "Record head 1 Hexadecimal ‘20’"),
    ("Format of the issuer public key certificate output file",
     "Table 8 Issuer Public Key Certificate Output Files"),
    ("What is in the Root CA single signature data?", "Table 11 Root CA Single Signature Data"),
    ("Who signs the issuer public key and what is written to the card during personalization?",
     "Root CA uses its own Private Key"),
    ("Which hash algorithm indicator value is used?", "Hash algorithm indicator 1"),
    ("Public key input file format for an issuer certificate request", "Table 5 Public Key Input Files"),
    ("Service identifier value for stored-value e-cash", "01010600"),
    # Follow-up searches in the spec's own words, as the agent makes them
    # when the first search didn't answer the question
    ("Table 4 Data of Root CA public key certificate", "Record head 1 Hexadecimal ‘21’"),
    ("Table 3 Unsigned Root CA Public Key Output Extension record head", "Record head 1 Hexadecimal ‘20’"),
]


def meaning_only(question: str) -> list[dict]:
    """The old search (vectors only), kept here for comparison."""
    ids, _ = kb._meaning_search(question, kb.TOP_K)
    chunks = kb._get_keyword_index()["chunks"]
    return [{"content": chunks[i][0], "page": chunks[i][1]["page"]} for i in ids]


def check_cases_exist() -> None:
    """Make sure every expected text is really in the index (catches typos)."""
    documents = kb._get_collection().get(include=["documents"])["documents"]
    for _, expected in CASES:
        if not any(expected in d for d in documents):
            raise SystemExit(f"Expected text not found in any chunk: {expected!r}")


def evaluate(search, label: str) -> int:
    hits = 0
    print(f"\n=== {label} ===")
    for question, expected in CASES:
        results = search(question)
        rank = next((i + 1 for i, r in enumerate(results) if expected in r["content"]), None)
        hits += rank is not None
        mark = f"rank {rank}" if rank else "MISS"
        pages = [r["page"] for r in results]
        print(f"  {mark:7} pages {str(pages):24} | {question[:70]}")
    print(f"  -> {hits}/{len(CASES)} answered in the top {kb.TOP_K}")
    return hits


if __name__ == "__main__":
    kb.build_index()
    check_cases_exist()
    evaluate(meaning_only, "meaning search only (old)")
    evaluate(kb.search_articles, "hybrid search (search_articles)")
