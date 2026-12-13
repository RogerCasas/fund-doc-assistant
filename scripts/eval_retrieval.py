"""
Measure how often retrieval finds the right fund and KID section.

PLAN
  data/eval/retrieval.csv holds the eval questions that name funds already in the
  corpus, with the fund(s) and the KID section(s) that contain the answer (our own
  labels, no KID text). For each question we retrieve k chunks (5 for one fund, 5 per
  fund for comparisons) and score:
    - fund recall: share of the expected funds that appear in the hits;
    - section hit: at least one hit is from an expected fund AND an accepted section.
  Questions about funds whose KID isn't fetched yet are skipped and reported.
  Run:  python scripts/eval_retrieval.py  [--verbose]
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from fund_doc_assistant.ingest.manifest import load_manifest
from fund_doc_assistant.retrieve.bm25 import BM25Index
from fund_doc_assistant.retrieve.router import search

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
K_PER_FUND = 5


# GOAL:   one score line per question plus the averages.
# HOW:    router.search (fund routing + BM25), or plain BM25 with --no-routing;
#         k = 5 per expected fund either way.
# RESULT: printed metrics; exit 1 if chunks.jsonl is missing.
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--no-routing", action="store_true", help="plain BM25 baseline")
    args = parser.parse_args()

    path = DATA / "chunks.jsonl"
    if not path.exists():
        print("data/chunks.jsonl not found. Run scripts/build_chunks.py first.")
        return 1
    chunks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    in_corpus = {str(c["fund_id"]) for c in chunks}
    names = {f.fund_id: f.fund for f in load_manifest(DATA / "manifest.csv")}
    index = BM25Index(chunks, fund_names=names)

    rows = list(csv.DictReader((DATA / "eval" / "retrieval.csv").open(encoding="utf-8")))
    recalls, section_hits, skipped = [], [], []
    for row in rows:
        expected = row["fund_ids"].split(";")
        if not set(expected) <= in_corpus:
            skipped.append(row["qid"])
            continue
        sections = set(row["sections"].split("|"))
        if args.no_routing:
            hits = index.search(row["question"], top_k=K_PER_FUND * len(expected))
        else:
            hits = search(index, row["question"], names, k_per_fund=K_PER_FUND)
        found = {str(h.chunk["fund_id"]) for h in hits}
        recall = len(found & set(expected)) / len(expected)
        section_ok = any(
            h.chunk["fund_id"] in expected and h.chunk["section"] in sections for h in hits
        )
        recalls.append(recall)
        section_hits.append(section_ok)
        if args.verbose or recall < 1 or not section_ok:
            got = ", ".join(
                f"{h.chunk['fund_id']}:p{h.chunk['page']}:{h.chunk['section']}" for h in hits
            )
            print(
                f"Q{row['qid']:>2} recall {recall:.2f} section {'ok' if section_ok else 'MISS'}  "
                f"want {row['fund_ids']} [{row['sections']}]  got {got}"
            )

    n = len(recalls)
    print(f"\n{n} questions scored, {len(skipped)} skipped (fund not fetched): {skipped}")
    print(f"fund recall@k  {sum(recalls) / n:.2f}")
    print(f"section hit@k  {sum(section_hits) / n:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
