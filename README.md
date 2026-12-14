# fund-doc-assistant

[![CI](https://github.com/RogerCasas/fund-doc-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/RogerCasas/fund-doc-assistant/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> 🚧 Work in progress. Milestone 5 of 6: answers with citations, advice refusal and computed comparisons; the evaluation runs in GitHub Actions. Next: a demo and the public release.

## The business problem
Bankers and clients ask simple, factual questions about investment funds: how risky is it, what does it cost, how long should I hold it? The answers sit in regulatory documents (PRIIPs KIDs) that are short but dense, and they come in several languages. In Andorra and Catalonia people ask those questions in Catalan, Spanish or English. The assistant must **inform, never advise**.

Inspired by public announcements of AI fund assistants for private bankers. Not affiliated with any bank.

## What I built (planned)
- Questions in **Catalan, Spanish or English** over **27 public fund KIDs** from 15 managers. The KIDs are fetched from the CNMV public register and are not stored in this repo.
- **Every answer cites document and page.**
- **Comparisons and corpus-wide questions** (costs, fees, risk indicator, holding period, income policy), computed in code from a hand-checked table so the numbers stay exact.
- **Advice refusal:** questions that ask for a personal recommendation get a polite refusal and a pointer to a banker (MiFID II: information vs advice).
- **Runs fully local and free:** retrieval and answers use open models through [Ollama](https://ollama.com) (bge-m3 embeddings, a 7–8B chat model). No API key, and no document text leaves the machine.
- FastAPI + Docker. GitHub Actions runs lint, tests and the evaluation on every push.

## Results
How the evaluation runs:
- **On every push** (CI, no model, no KIDs): lint, unit tests and a gold check of the computed comparisons (`scripts/eval_compare.py`, 17 questions).
- **Weekly and on demand** (GitHub Actions → *Eval*): fetches the KIDs from their public sources, starts Ollama on the runner, and runs the retrieval and answer evals. The metrics appear on the run page and as a JSON artifact; no KID text or answer leaves the runner.
- **Locally**: the same scripts, faster on a laptop (see *Run it locally*).

Retrieval check (M3, 24 KIDs, 29 questions, k = 5 per fund). "Tune" = the 20 questions used to tune the BM25 term map; "held-out" = 9 added afterwards (7 name no fund). Embeddings: bge-m3 (quantised GGUF, 437 MB, from Hugging Face) via Ollama, run locally.

| Retriever | Fund routing | Fund recall | Section hit (tune) | Section hit (held-out) |
|---|---|---|---|---|
| BM25 | no | 0.81 | 0.65 | 0.89 |
| BM25 | yes | 1.00 | 0.95 | 0.89 |
| Dense (bge-m3) | no | 0.98 | 0.90 | **1.00** |
| Dense (bge-m3) | yes | 1.00 | 0.95 | **1.00** |
| Hybrid (RRF) | no | 0.98 | 0.85 | 0.89 |
| Hybrid (RRF) | yes | 1.00 | 0.95 | 0.89 |

Dense retrieval with fund routing is the default for now: it matches the best score on the tuning questions and is the only one to get every held-out question, with no hand-written term map. Plain RRF fusion did not help here. The held-out set is small (one question = 0.11), so this is re-checked on the full 50-question eval.

Answer check (M4, qwen2.5:7b via Ollama on a laptop CPU). Two question sets: **dev** (50 questions, used to find and fix problems, so its scores are optimistic) and **held-out** (20 questions written later and frozen, never used to decide a fix; the honest number).

| Set | Run | Refusal precision / recall | "Not in the documents" when it should | Cites the expected fund | Key fact correct | Median s / question |
|---|---|---|---|---|---|---|
| dev | first full run | 0.83 / 1.00 | 0.83 | 0.86 | – | 17 |
| dev | after fixes + computed comparisons | 1.00 / 1.00 | 1.00 | 0.95 | – | 15 |
| held-out | baseline (before computed comparisons) | 1.00 / 1.00 | 0.50 (n=2) | 0.86 | 0.79 | 18 |
| held-out | **end of M4** | **1.00 / 1.00** | **0.50** (n=2) | **1.00** | **0.93** (13/14, graded by hand) | 17 |
| dev | first CI run (GitHub runner, CPU) | 1.00 / 1.00 | 0.83 | 0.95 | – | 132 |
| held-out 2 | **end of M5** (fresh set, first run) | **1.00 / 1.00** | **0.33** (n=3) | **0.93** | **0.79** (11/14, graded by hand) | 17 |

The first CI run ([Eval workflow](https://github.com/RogerCasas/fund-doc-assistant/actions/workflows/eval.yml), 2026-12-14) fetched 24 of 27 KIDs, got the 14 computed comparisons right and matched the laptop on retrieval (dense + routing: fund recall 1.00, section hit 0.95 / 1.00). Answers match except one not-in-the-documents question that was answered anyway; the same model on a different CPU and Ollama build does not give byte-identical output even at temperature 0. The GitHub runner has no GPU, so the dev set takes about 80 minutes (132 s per question), which is why the answer eval runs weekly and not on every push.

The held-out misses: asked for funds with SRI *equal to* 5, it listed every fund with its SRI instead of filtering (the query only supports "or less" / "or more" bounds), and a 2024 return (not in a KID) was answered with a performance scenario. The automatic key-fact check passed the first one because the right names were in the long list; a reminder that cheap metrics need a human look. Both gaps are general and go to the next milestone, which also needs fresh held-out questions, since these 20 have now been looked at. That fresh set is `data/eval/heldout2.csv` (20 new questions, frozen before any run, including funds with no KID in the corpus and a long Catalan answer); its first run is the honest number for M5. Graded by hand: all 10 single-fund facts right; the misses were questions about funds with no KID in the corpus answered with a look-alike fund's figures (Fidelity S&P 500 → Vanguard U.S. 500), a success fee (*comissió d'èxit*) read as an exit fee once accents were stripped, no filter for a fund family ("Vanguard funds"), and an "explain…" question sent to the comparison table. All four are fixed in general form (the next set of fresh questions will show whether the fixes hold).

What made the difference: comparisons ("which bond funds have SRI 2 or less?") are **computed in code**. The model only turns the question into a small query, and Python filters and sorts a table of figures checked by hand against each KID, so the numbers never pass through the model. Known gaps: performance-scenario tables come out of the PDFs with scrambled columns, so scenario figures can be wrong. Answers in Catalan sometimes slip into Spanish.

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
ollama pull bge-m3                 # local embedding model, free, runs offline
# if that download is blocked: ollama pull hf.co/gpustack/bge-m3-gguf  (then add --model hf.co/gpustack/bge-m3-gguf)
python scripts/search.py "¿Cuál es el SRI de Cobas Renta?"     # dense by default
python scripts/eval_retrieval.py   # compares bm25 / dense / hybrid, with and without routing
```
Ask questions (local chat model via Ollama). On Windows these commands are for **CMD**: activate the environment with `.venv\Scripts\activate.bat` (PowerShell blocks `Activate.ps1` by default and uses `$env:NAME="value"` instead of `set`).
```bash
ollama pull qwen2.5:7b             # ~4.7 GB; any Ollama chat model works (set OLLAMA_MODEL)
set FDA_EMBED_MODEL=hf.co/gpustack/bge-m3-gguf   # only if you pulled bge-m3 from Hugging Face
python scripts/ask.py "Quin és l'indicador de risc de Cobas Renta?" --lang ca
python scripts/eval_answers.py     # 50 questions: refusal precision/recall, abstention, citations, speed
python scripts/eval_answers.py --set heldout   # 20 frozen questions never used to tune anything: the honest score
uvicorn fund_doc_assistant.main:app   # POST /ask at http://localhost:8000/docs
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
