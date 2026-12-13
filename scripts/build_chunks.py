"""
Turn the extracted pages into chunks for retrieval.

PLAN
  Read every data/pages/<fund_id>_<isin>.json written by fetch.py, split it with
  ingest.chunk.chunk_pages, and write one JSON object per line to data/chunks.jsonl
  (git-ignored: it holds KID text). Print a per-fund summary so a fund whose headings
  were not recognised ("unknown" sections) stands out.
  Run:  python scripts/build_chunks.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

from fund_doc_assistant.ingest.chunk import chunk_pages

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


# GOAL:   build data/chunks.jsonl from data/pages/.
# HOW:    chunk each pages file in fund order; count chunks per section for the summary.
# RESULT: exit 0 with a summary, or 1 if there are no pages yet (run fetch.py first).
def main() -> int:
    files = sorted((DATA / "pages").glob("*.json"))
    if not files:
        print("No pages found in data/pages/. Run scripts/fetch.py first.")
        return 1
    total = 0
    with (DATA / "chunks.jsonl").open("w", encoding="utf-8") as out:
        for path in files:
            doc = json.loads(path.read_text(encoding="utf-8"))
            chunks = chunk_pages(doc["fund_id"], doc["isin"], doc["pages"])
            for chunk in chunks:
                out.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
            sections = Counter(c.section for c in chunks)
            summary = " ".join(f"{k}:{v}" for k, v in sorted(sections.items()))
            print(f"{doc['fund_id']}  {len(chunks):3d} chunks  {summary}")
            total += len(chunks)
    print(f"\n{total} chunks from {len(files)} KIDs -> data/chunks.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
