"""
Turn the eval metrics (JSON files written with --json) into a Markdown summary.

PLAN
  The Eval workflow writes results/compare.json, results/retrieval.json and
  results/answers_<set>.json. This script prints one Markdown section per file, so
  the numbers show on the workflow run page (GitHub job summary) and can be pasted
  into the README. Only metrics go in: no question text, no KID text.
  Run:  python scripts/eval_summary.py results/  >> "$GITHUB_STEP_SUMMARY"
"""

import json
import sys
from pathlib import Path


def fmt(value: object) -> str:
    return "–" if value is None else str(value)


# GOAL:   one Markdown block per metrics file that exists.
# HOW:    fixed column order per kind of file; missing files are noted, not errors.
# RESULT: Markdown on stdout.
def main(folder: Path) -> int:
    print("## Eval results\n")
    compare = folder / "compare.json"
    if compare.exists():
        c = json.loads(compare.read_text())
        score = f"{c['compare_correct']}/{c['compare_total']}"
        print(f"**Computed comparisons** (gold, no model): {score}\n")
    retrieval = folder / "retrieval.json"
    if retrieval.exists():
        print("**Retrieval** (5 chunks per fund)\n")
        print("| Retriever | Routing | Fund recall | Section hit (tune) | Section hit (held-out) |")
        print("|---|---|---|---|---|")
        for r in json.loads(retrieval.read_text()):
            routing = "yes" if r["routing"] else "no"
            print(
                f"| {r['retriever']} | {routing} | {r['fund_recall']} | {r['section_tune']} "
                f"| {r['section_heldout']} |"
            )
        print()
    answers = sorted(folder.glob("answers_*.json"))
    if answers:
        print("**Answers**\n")
        print(
            "| Set | Model | Questions | Refusal P / R | Not-found when it should "
            "| Cites expected fund | Key fact (auto) | Median s | Errors |"
        )
        print("|---|---|---|---|---|---|---|---|---|")
        for path in answers:
            a = json.loads(path.read_text())
            print(
                f"| {a['set']} | {a['model']} | {a['questions']} "
                f"| {fmt(a['refusal_precision'])} / {fmt(a['refusal_recall'])} "
                f"| {fmt(a['abstention'])} | {fmt(a['citation_coverage'])} "
                f"| {fmt(a['key_fact_accuracy'])} | {fmt(a['median_seconds'])} "
                f"| {len(a['errors'])} |"
            )
    if not (compare.exists() or retrieval.exists() or answers):
        print("No metrics found.")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "results")))
