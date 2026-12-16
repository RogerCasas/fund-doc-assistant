"""Sanity checks on the frozen eval question sets (no model, no KIDs needed)."""

import csv
import re
from pathlib import Path

EVAL = Path(__file__).resolve().parents[1] / "data" / "eval"
MANIFEST = EVAL.parent / "manifest.csv"
TYPES = {"fact", "cmp", "refuse", "none", "border"}


# GOAL:   every held-out row is well formed: known type and language, fund ids in the
#         manifest, key regexes that compile, and no qid shared between sets.
# HOW:    read the CSVs and check each row.
# RESULT: a broken question set fails on every push, not an hour into the CI eval.
def test_heldout_sets_are_well_formed():
    funds = {r["fund_id"] for r in csv.DictReader(MANIFEST.open(encoding="utf-8"))}
    seen: set[str] = set()
    for name in ("heldout.csv", "heldout2.csv", "heldout3.csv"):
        rows = list(csv.DictReader((EVAL / name).open(encoding="utf-8")))
        assert len(rows) == 20, name
        for r in rows:
            assert r["qid"] not in seen, f"{name}: duplicate qid {r['qid']}"
            seen.add(r["qid"])
            assert r["type"] in TYPES and r["lang"] in {"ca", "es", "en"}
            assert set(filter(None, r["fund_ids"].split(";"))) <= funds
            for key in filter(None, r["keys"].split(";")):
                re.compile(key)
