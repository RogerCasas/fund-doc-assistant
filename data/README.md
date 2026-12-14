# Data

`manifest.csv` lists the 27 funds in the corpus: id, name, share class, ISIN, manager,
category, KID language, where to get the KID, KID date, risk indicator (SRI) and
recommended holding period. KID dates, SRI and holding period were read from each KID
in December 2026. Funds with an empty `source_url` still need their KID located.

`kid_fields.csv` holds the cost figures used for comparison questions: ongoing
management and other costs (% per year), entry, exit and performance fees, income
policy, and the KID page they come from. They were checked by hand on 2026-12-14
against each KID's cost table, read with pypdf's layout mode (plain extraction
scrambles the table cells). These are facts from the KIDs, not copies of them. When a
KID is updated, re-check its row.

Fund documents (PRIIPs KIDs) are **not committed**. Fetch them on your own machine:

```bash
pip install -e .
python scripts/fetch.py            # all funds with a source
python scripts/fetch.py --only F07 # one fund
```

This writes `data/pdfs/` (the PDFs plus `fetch_log.csv` with SHA-256 hashes) and
`data/pages/` (text per page, the input for retrieval). Both folders are git-ignored.

Why: CNMV KID links expire, so the manifest stores the fund's register page, and the
script resolves the current KID at fetch time. The CNMV allows faithful, unaltered
reproduction of its information, and the documents belong to their issuers, so this
repo links to the source and never redistributes the files.
