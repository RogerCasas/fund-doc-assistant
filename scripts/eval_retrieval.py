"""
Measure how often retrieval finds the right fund and KID section.

PLAN
  data/eval/retrieval.csv holds eval questions with the fund(s) and KID section(s)
  that contain the answer (our own labels, no KID text). For each question and each
  retriever we take 5 chunks per expected fund and score:
    - fund recall: share of the expected funds that appear in the hits;
    - section hit: at least one hit is from an expected fund AND an accepted section.
  Rows with an empty fund_ids column are questions that name no fund (e.g. "which
  funds have SRI 2?"); they are scored on section only, over the whole corpus.
  The "split" column marks the 20 questions used to tune the BM25 term map ("tune")
  and the ones added afterwards ("heldout"); section hit is shown for both.
  By default it compares bm25, dense and hybrid, each with and without fund routing.
  Run:  python scripts/eval_retrieval.py  [--retrievers bm25,hybrid] [--model bge-m3]
        [--json scores.json]
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from fund_doc_assistant.ingest.manifest import load_manifest
from fund_doc_assistant.retrieve.build import KINDS, build_retriever
from fund_doc_assistant.retrieve.dense import DEFAULT_MODEL
from fund_doc_assistant.retrieve.hybrid import Retriever
from fund_doc_assistant.retrieve.router import search

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
K_PER_FUND = 5


# GOAL:   score one retriever on all questions.
# HOW:    routed or plain search; recall over expected funds, section hit over hits.
# RESULT: (fund recall, section hit on tune, section hit on heldout, misses).
def score(
    retriever: Retriever, rows: list[dict[str, str]], names: dict[str, str], routed: bool
) -> tuple[float, float, float, list[str]]:
    recalls, misses = [], []
    section_hits: dict[str, list[bool]] = {"tune": [], "heldout": []}
    for row in rows:
        expected = [f for f in row["fund_ids"].split(";") if f]
        sections = set(row["sections"].split("|"))
        k = K_PER_FUND * max(len(expected), 1)
        if routed:
            hits = search(retriever, row["question"], names, k_per_fund=K_PER_FUND)
        else:
            hits = retriever.search(row["question"], top_k=k)
        if expected:
            found = {str(h.chunk["fund_id"]) for h in hits}
            recalls.append(len(found & set(expected)) / len(expected))
        section_ok = any(
            (not expected or h.chunk["fund_id"] in expected) and h.chunk["section"] in sections
            for h in hits
        )
        section_hits[row["split"]].append(section_ok)
        if not section_ok or (expected and recalls[-1] < 1):
            got = ", ".join(
                f"{h.chunk['fund_id']}:p{h.chunk['page']}:{h.chunk['section']}" for h in hits[:5]
            )
            misses.append(
                f"Q{row['qid']:>2} want {row['fund_ids'] or '*'} [{row['sections']}] got {got}"
            )

    def mean(xs: list[float] | list[bool]) -> float:
        return sum(xs) / len(xs) if xs else float("nan")

    return mean(recalls), mean(section_hits["tune"]), mean(section_hits["heldout"]), misses


# GOAL:   print a comparison table (and misses with --verbose).
# HOW:    build each retriever once; skip dense/hybrid with a clear note if Ollama fails.
# RESULT: table on stdout; exit 1 if chunks.jsonl is missing.
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrievers", default=",".join(KINDS))
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama embedding model")
    parser.add_argument("--verbose", action="store_true", help="list the misses")
    parser.add_argument("--json", type=Path, help="also write the scores here (for CI)")
    args = parser.parse_args()

    path = DATA / "chunks.jsonl"
    if not path.exists():
        print("data/chunks.jsonl not found. Run scripts/build_chunks.py first.")
        return 1
    chunks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    in_corpus = {str(c["fund_id"]) for c in chunks}
    names = {f.fund_id: f.fund for f in load_manifest(DATA / "manifest.csv")}

    rows = list(csv.DictReader((DATA / "eval" / "retrieval.csv").open(encoding="utf-8")))
    skipped = [
        r["qid"] for r in rows if not {f for f in r["fund_ids"].split(";") if f} <= in_corpus
    ]
    rows = [r for r in rows if r["qid"] not in skipped]
    print(
        f"{len(rows)} questions ({sum(1 for r in rows if not r['fund_ids'])} name no fund), "
        f"{len(skipped)} skipped (fund not fetched): {skipped}\n"
    )
    header = f"{'retriever':<22} {'routing':<8} {'fund recall':>11} {'section (tune)':>14}"
    print(f"{header} {'section (held-out)':>18}")

    scores = []
    for kind in args.retrievers.split(","):
        try:
            retriever = build_retriever(kind, chunks, names, DATA, model=args.model)
        except RuntimeError as error:
            print(f"{kind:<22} skipped: {error}")
            continue
        label = kind if kind == "bm25" else f"{kind} ({args.model})"
        for routed in (False, True):
            recall, tune, heldout, misses = score(retriever, rows, names, routed)
            route = "yes" if routed else "no"
            print(f"{label:<22} {route:<8} {recall:>11.2f} {tune:>14.2f} {heldout:>18.2f}")
            scores.append(
                {
                    "retriever": label,
                    "routing": routed,
                    "fund_recall": round(recall, 3),
                    "section_tune": round(tune, 3),
                    "section_heldout": round(heldout, 3),
                }
            )
            if args.verbose:
                print("\n".join(f"    {m}" for m in misses))
    if args.json:
        args.json.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
