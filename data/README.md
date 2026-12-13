# Data

Fund documents (PRIIPs KIDs) are **not committed**. In milestone 3:
- `manifest.csv` lists each fund: name, ISIN, manager, CNMV fund page, KID date.
- `scripts/fetch.py` resolves the current KID from the CNMV public register and downloads it into `data/pdfs/` (git-ignored).

Why: the CNMV allows faithful, unaltered reproduction of its information, and the documents belong to their issuers. Linking to the source and fetching locally keeps this repo free of third-party documents.
