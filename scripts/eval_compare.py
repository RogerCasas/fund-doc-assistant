"""
Check the computed comparisons against gold answers, with no model and no KIDs.

PLAN
  Comparison answers are produced by code (answer.compare) from the checked key
  figures, so their correctness can be tested deterministically, on every push.
  data/eval/compare_gold.csv gives, for each comparison question of the dev and
  held-out sets, the fields a correct model parse returns and the funds the answer
  must list. The script replays the real path (fund names, comparison detection,
  guards on bounds/order, fund selection, filtering and sorting) with that parse
  standing in for the model, then compares the funds listed:
    set        the same funds, any order;
    order      the same funds in this exact order;
    monotonic  the same funds, sorted by the first field (ties in any order).
  Run:  python scripts/eval_compare.py  [--json results.json]
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from fund_doc_assistant.answer.compare import parse_query, run_query
from fund_doc_assistant.answer.fields import is_comparison, load_key_figures, select_funds
from fund_doc_assistant.ingest.manifest import load_manifest
from fund_doc_assistant.retrieve.router import find_funds

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


# GOAL:   run every gold row and say which pass.
# HOW:    fake chat returns the gold fields (and deliberately unhelpful bounds/order,
#         so the guards are exercised); listed funds come from the answer citations.
# RESULT: list of (qid, passed, detail).
def run() -> list[tuple[str, bool, str]]:
    funds = load_manifest(DATA / "manifest.csv")
    names = {f.fund_id: f.fund for f in funds}
    by_isin = {f.isin: f.fund_id for f in funds}
    figures = load_key_figures(DATA / "kid_fields.csv", funds)
    questions = {}
    for file in ("questions.csv", "heldout.csv", "heldout2.csv", "heldout3.csv"):
        for q in csv.DictReader((DATA / "eval" / file).open(encoding="utf-8")):
            questions[q["qid"]] = q
    results = []
    for gold in csv.DictReader((DATA / "eval" / "compare_gold.csv").open(encoding="utf-8")):
        q = questions[gold["qid"]]
        parse = {"fields": gold["fields"].split(";"), "min_value": None, "max_value": None}
        parse |= {"no_fee": "fee" in gold["fields"], "order": "none", "top": None}

        def chat(
            system: str, user: str, schema: dict[str, object], parse: dict = parse
        ) -> dict[str, object]:
            return parse

        named = find_funds(q["question"], names)
        query = parse_query(q["question"], chat) if is_comparison(q["question"], named) else None
        if query is None:
            results.append((gold["qid"], False, "not routed to the computed path"))
            continue
        chosen = select_funds(q["question"], named, figures, names)
        missing = [f for f in named if f not in figures]
        table = run_query(query, chosen, missing, figures, names, q["lang"])
        listed = [by_isin[label.rsplit("(", 1)[-1].rstrip(")")] for label, _ in table.citations]
        expected = [f for f in gold["expected"].split(";") if f]
        if gold["check"] == "order":
            ok = listed == expected
        elif gold["check"] == "monotonic":
            field = query["fields"][0]  # type: ignore[index]
            values = [float(getattr(figures[f], field)) for f in listed]
            ok = set(listed) == set(expected) and values == sorted(values, reverse=True)
        else:
            ok = set(listed) == set(expected)
        results.append((gold["qid"], ok, f"listed {';'.join(listed) or '-'}"))
    return results


# GOAL:   print the score (and optionally save it as JSON for the CI summary).
# RESULT: exit 0 if every gold row passes, 1 otherwise.
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, help="write the metrics here")
    args = parser.parse_args()
    results = run()
    for qid, ok, detail in results:
        print(f"Q{qid:>3} {'ok ' if ok else 'FAIL'} {detail}")
    passed = sum(ok for _, ok, _ in results)
    print(f"\ncomputed comparisons correct: {passed}/{len(results)}")
    if args.json:
        args.json.write_text(json.dumps({"compare_correct": passed, "compare_total": len(results)}))
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
