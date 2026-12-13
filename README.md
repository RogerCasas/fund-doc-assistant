# fund-doc-assistant

[![CI](https://github.com/RogerCasas/fund-doc-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/RogerCasas/fund-doc-assistant/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> 🚧 Work in progress. Milestone 2 of 6: repo skeleton (API, Docker, CI). Retrieval and answers are not built yet.

## The business problem
Bankers and clients ask simple, factual questions about investment funds: how risky is it, what does it cost, how long should I hold it? The answers sit in regulatory documents (PRIIPs KIDs) that are short but dense, and they come in several languages. In Andorra and Catalonia people ask those questions in Catalan, Spanish or English. The assistant must **inform, never advise**.

Inspired by public announcements of AI fund assistants for private bankers. Not affiliated with any bank.

## What I built (planned)
- Questions in **Catalan, Spanish or English** over **27 public fund KIDs** from 15 managers. The KIDs are fetched from the CNMV public register and are not stored in this repo.
- **Every answer cites document and page.**
- **Comparison tables** for 2–4 funds (costs, risk indicator, holding period), built from extracted fields so the numbers stay exact.
- **Advice refusal:** questions that ask for a personal recommendation get a polite refusal and a pointer to a banker (MiFID II: information vs advice).
- FastAPI + Docker. GitHub Actions runs lint, tests and the evaluation on every push.

## Results
_Coming in milestone 5:_ retrieval hit rate, answer correctness, citation accuracy and refusal accuracy on a 50-question CA/ES/EN eval set.

Early retrieval check (M3, 23 KIDs, 20 eval questions that name fetched funds, k = 5 per fund):

| Retriever | Fund recall@k | Section hit@k |
|---|---|---|
| BM25 over the whole corpus | 0.79 | 0.65 |
| Fund-name routing + BM25 | 1.00 | 0.95 |

These questions were also used to tune the cross-language term map, so the numbers are optimistic. `data/eval/retrieval.csv` now also has held-out questions (added after tuning, several naming no fund); dense and hybrid results with a local embedding model come next.

## Demo
_Coming in milestone 6: a 2-minute GIF._

## Run it locally
```bash
pip install -e ".[dev]"
uvicorn fund_doc_assistant.main:app --reload   # http://localhost:8000/docs
pytest -q && ruff check .
```
Build the corpus and try retrieval (KIDs are downloaded to your machine, never committed):
```bash
python scripts/fetch.py            # download KIDs listed in data/manifest.csv
python scripts/build_chunks.py     # pages -> data/chunks.jsonl
ollama pull bge-m3                 # local embedding model (~1.2 GB), free, runs offline
python scripts/search.py "¿Cuál es el SRI de Cobas Renta?"     # hybrid by default
python scripts/eval_retrieval.py   # compares bm25 / dense / hybrid, with and without routing
```
With Docker:
```bash
docker build -t fund-doc-assistant .
docker run -p 8000:8000 fund-doc-assistant
```

## Limitations & compliance
- Educational portfolio project. **Not investment advice.** Answers can be wrong; always check the official KID.
- Uses only public documents, with links to their official sources. The documents remain their issuers' property and are not redistributed here.
- No personal data, no bank logos, no affiliation with any financial institution.

## License
[MIT](LICENSE)
