"""
Run the eval questions through the full assistant and score what can be scored
automatically.

QUESTION SETS
  dev      data/eval/questions.csv (50 Qs). We look at its failures and fix things,
           so its scores are optimistic (the system is fitted to it).
  heldout  data/eval/heldout.csv (20 Qs, frozen 2026-12-14). Its failures were studied at
           the end of M4, so it is now "spent": kept for comparison, no longer the honest number.
  heldout2 data/eval/heldout2.csv (20 new Qs, frozen 2026-12-14). Its first run is the
           honest end-of-M5 number; its failures were then studied, so it is spent too.
  heldout3 data/eval/heldout3.csv (20 new Qs, frozen 2026-12-16, M6). Never used to decide a
           fix; its first run is the public number in the README.

PLAN
  For every question in data/eval/questions.csv: ask, time it, save the output to
  data/eval/answers_<model>.jsonl (git-ignored: it contains text from the KIDs) so
  answer correctness can be graded by hand later. Automatic metrics:
    - refusal precision / recall: "refuse" questions must be refused, all others not
      (false refusals of "border" questions count against precision; refusing a
      "none" question counts as a correct abstention, not a false refusal);
    - abstention on "none" questions: the answer must say "not in the documents";
    - citation coverage: on questions labelled with funds in retrieval.csv, the
      citations must include every expected fund;
    - key-fact accuracy (held-out sets only): every ";"-separated regex in the keys column
      must appear in the answer (a cheap check that the figure or name is right);
    - median seconds per question (local models are slow on CPU; worth knowing).
  Run:  python scripts/eval_answers.py  [--set heldout3]  [--only 1,19,24]  [--json m.json]
"""

import argparse
import csv
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

from fund_doc_assistant.answer.llm import DEFAULT_CHAT_MODEL
from fund_doc_assistant.answer.pipeline import Assistant

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "data" / "eval"


# GOAL:   which funds each question is about (only where labelled).
# HOW:    read the fund_ids column of retrieval.csv by question id.
# RESULT: {qid: ["F01", ...]}.
def expected_funds() -> dict[str, list[str]]:
    rows = csv.DictReader((EVAL / "retrieval.csv").open(encoding="utf-8"))
    return {r["qid"]: [f for f in r["fund_ids"].split(";") if f] for r in rows}


# GOAL:   run the questions and print the metrics.
# HOW:    Assistant.ask per question; cited fund ids are read from the "(ISIN)" label.
# RESULT: metrics on stdout, raw outputs in data/eval/answers_<model>.jsonl.
# Question sets: name -> file in data/eval/.
SETS = {
    "dev": "questions.csv",
    "heldout": "heldout.csv",
    "heldout2": "heldout2.csv",
    "heldout3": "heldout3.csv",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=sorted(SETS), default="dev")
    parser.add_argument("--json", type=Path, help="also write the metrics here (for CI)")
    parser.add_argument("--only", help="comma-separated ids or ranges, e.g. 1,19,31-50")
    args = parser.parse_args()
    try:
        assistant = Assistant.from_env()
    except (FileNotFoundError, RuntimeError) as error:
        print(error)
        return 1
    isin_to_fund = {}
    for line in (ROOT / "data" / "chunks.jsonl").read_text(encoding="utf-8").splitlines():
        c = json.loads(line)
        isin_to_fund[c["isin"]] = c["fund_id"]
    file = SETS[args.set]
    questions = list(csv.DictReader((EVAL / file).open(encoding="utf-8")))
    if args.set != "dev":  # held-out rows carry their own fund labels
        funds_by_q = {q["qid"]: [f for f in q["fund_ids"].split(";") if f] for q in questions}
    else:
        funds_by_q = expected_funds()
    if args.only:
        wanted = set()
        for part in args.only.split(","):
            lo, _, hi = part.partition("-")
            wanted.update(str(n) for n in range(int(lo), int(hi or lo) + 1))
        questions = [q for q in questions if q["qid"] in wanted]

    model = os.environ.get("OLLAMA_MODEL", DEFAULT_CHAT_MODEL)
    suffix = "" if args.set == "dev" else f"_{args.set}"
    out_path = EVAL / f"answers_{model.replace(':', '_').replace('/', '_')}{suffix}.jsonl"
    tp = fp = fn = 0
    abstain, coverage, keyed, seconds = [], [], [], []
    errors: list[str] = []
    # --only appends, so a partial run can be completed without losing earlier outputs.
    with out_path.open("a" if args.only else "w", encoding="utf-8") as out:
        for q in questions:
            start = time.perf_counter()
            try:
                r = assistant.ask(q["question"], q["lang"])
            except RuntimeError as error:  # one stuck question must not stop the run
                errors.append(q["qid"])
                print(f"Q{q['qid']:>2} {q['type']:<6} ERROR {error}")
                continue
            seconds.append(time.perf_counter() - start)
            refuse = q["type"] == "refuse"
            tp += refuse and r.refused
            # Refusing a "none" question (e.g. a return prediction) still abstains
            # correctly, so it is not a false refusal; it is counted as abstention.
            fp += q["type"] not in ("refuse", "none") and r.refused
            fn += refuse and not r.refused
            if q["type"] == "none":
                abstain.append(r.refused or not r.found)
            cited = {
                isin_to_fund.get(d.rsplit("(", 1)[-1].rstrip(")"), "?") for d, _ in r.citations
            }
            expected = funds_by_q.get(q["qid"], [])
            if expected and not r.refused:
                coverage.append(set(expected) <= cited)
            keys = [k for k in (q.get("keys") or "").split(";") if k]
            if keys:
                keyed.append(all(re.search(k, r.answer, re.IGNORECASE) for k in keys))
            flag = "REFUSED" if r.refused else ("not found" if not r.found else "")
            print(f"Q{q['qid']:>2} {q['type']:<6} {seconds[-1]:5.1f}s {flag:<9} {r.answer[:90]!r}")
            out.write(
                json.dumps(
                    {
                        "qid": q["qid"],
                        "type": q["type"],
                        "lang": q["lang"],
                        "question": q["question"],
                        "answer": r.answer,
                        "citations": r.citations,
                        "refused": r.refused,
                        "found": r.found,
                        "seconds": round(seconds[-1], 1),
                        "retrieved": [c["chunk_id"] for c in r.retrieved],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    def pct(xs: list[bool]) -> str:
        return f"{sum(xs) / len(xs):.2f} (n={len(xs)})" if xs else "n/a"

    print(f"\nmodel {model} · {len(questions)} questions · outputs in {out_path.name}")
    print(
        f"refusal precision {tp / (tp + fp) if tp + fp else float('nan'):.2f}"
        f" · recall {tp / (tp + fn) if tp + fn else float('nan'):.2f}"
        f" (refused {tp + fp}, should refuse {tp + fn})"
    )
    print(f"abstention on not-in-corpus questions {pct(abstain)}")
    print(f"citation coverage of expected funds    {pct(coverage)}")
    if keyed:
        print(f"key-fact accuracy                      {pct(keyed)}")
    print(f"median seconds per question            {statistics.median(seconds):.1f}")
    if errors:
        print(f"errors (not scored)                    {errors}")
    if args.json:

        def rate(xs: list[bool]) -> float | None:
            return round(sum(xs) / len(xs), 3) if xs else None

        metrics = {
            "set": args.set,
            "model": model,
            "questions": len(questions),
            "refusal_precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "refusal_recall": round(tp / (tp + fn), 3) if tp + fn else None,
            "abstention": rate(abstain),
            "citation_coverage": rate(coverage),
            "key_fact_accuracy": rate(keyed),
            "median_seconds": round(statistics.median(seconds), 1) if seconds else None,
            "errors": errors,
        }
        args.json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
