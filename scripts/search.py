"""
Try the retriever from the command line.

PLAN
  Load data/chunks.jsonl and the fund names from the manifest, build the BM25 index,
  and print the top hits for a question with fund, page and section, so you can see
  what the assistant would cite.
  Run:  python scripts/search.py "¿Cuál es el SRI de Cobas Renta?"  [--k 5]
"""

import argparse
import json
import sys
from pathlib import Path

from fund_doc_assistant.ingest.manifest import load_manifest
from fund_doc_assistant.retrieve.bm25 import BM25Index
from fund_doc_assistant.retrieve.router import search

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


# GOAL:   print the top-k chunks for one question.
# HOW:    BM25Index over all chunks, fund names from the manifest; show a text preview.
# RESULT: a ranked list on stdout; exit 1 if chunks.jsonl is missing.
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    path = DATA / "chunks.jsonl"
    if not path.exists():
        print("data/chunks.jsonl not found. Run scripts/build_chunks.py first.")
        return 1
    chunks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    names = {f.fund_id: f.fund for f in load_manifest(DATA / "manifest.csv")}
    index = BM25Index(chunks, fund_names=names)

    for rank, hit in enumerate(search(index, args.question, names, k_per_fund=args.k), start=1):
        c = hit.chunk
        preview = " ".join(str(c["text"]).split())[:160]
        print(f"{rank}. {hit.score:5.2f}  {c['fund_id']} {names.get(str(c['fund_id']), '')}")
        print(f"   p.{c['page']} [{c['section']}]  {preview}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
