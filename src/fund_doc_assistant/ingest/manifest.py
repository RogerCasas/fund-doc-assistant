"""
Read data/manifest.csv, the single list of funds in the corpus.

PLAN
  One frozen dataclass per row, so the rest of the code uses typed fields
  (fund.isin, fund.source_url) instead of raw dictionary keys.
"""

import csv
from dataclasses import dataclass
from pathlib import Path


# GOAL:   one typed record per fund.
# HOW:    a frozen dataclass mirroring the CSV columns; empty cells stay "".
# RESULT: downstream code can't silently mistype a column name.
@dataclass(frozen=True)
class Fund:
    fund_id: str
    fund: str
    share_class: str
    isin: str
    manager: str
    category: str
    kid_lang: str
    source: str  # "cnmv" (resolve the KID from the register) or "manager" (direct URL)
    source_url: str
    kid_date: str
    sri: str
    rhp_years: str
    notes: str

    @property
    def fetchable(self) -> bool:
        """True when we know where to get the KID from."""
        return bool(self.source_url)


# GOAL:   load the manifest.
# HOW:    csv.DictReader → Fund(**row); utf-8 because names contain accents (Japón, Estándar).
# RESULT: list[Fund] in file order.
def load_manifest(path: Path) -> list[Fund]:
    with path.open(encoding="utf-8", newline="") as f:
        return [Fund(**row) for row in csv.DictReader(f)]
