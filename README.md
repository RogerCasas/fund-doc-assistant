# fund-doc-assistant

[![CI](https://github.com/RogerCasas/fund-doc-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/RogerCasas/fund-doc-assistant/actions/workflows/ci.yml)
[![Eval](https://github.com/RogerCasas/fund-doc-assistant/actions/workflows/eval.yml/badge.svg)](https://github.com/RogerCasas/fund-doc-assistant/actions/workflows/eval.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A question-answering assistant over public investment-fund documents (PRIIPs KIDs), in **Catalan, Spanish and English**, that cites document and page, computes comparisons exactly, and refuses personal investment advice. It runs entirely on a laptop with open models: no API key, no cost per question.

I built it to understand how the AI fund assistants that private banks are announcing for their bankers work, and what it takes to make one trustworthy: retrieval you can measure, figures that don't drift, and a clear line between informing and advising.

## The business problem
Bankers and clients ask simple, factual questions about investment funds: how risky is it, what does it cost, how long should I hold it? The answers sit in regulatory documents (PRIIPs KIDs) that are short but dense, and they come in several languages. In Andorra and Catalonia people ask those questions in Catalan, Spanish or English. The assistant must **inform, never advise** (MiFID II).

Inspired by public announcements of AI fund assistants for private bankers. Not affiliated with any bank.

## What I built
- **24 public fund KIDs** from 14 managers (Spanish, Irish and Luxembourg funds), fetched from the CNMV public register and the managers' sites by a script. The documents are not stored in this repo.
- **Retrieval:** section-aware chunks with page numbers; dense embeddings (bge-m3) with **fund-name routing**, chosen over BM25 and hybrid by measurement.
- **Grounded answers with citations:** a local 7B model (qwen2.5 via Ollama) answers only from numbered passages in a JSON schema; citations are mapped to document and page **by code**, not written by the model.
- **Comparisons computed in code:** "which bond funds have SRI 2 or less?" The model only turns the question into a small query; Python filters and sorts a table of figures checked by hand against each KID, so the numbers never pass through the model.
- **Advice guardrail:** questions about what *you* should buy, sell or hold get a fixed refusal and a pointer to a banker; questions about risks and costs are answered.
- **Honest "not found":** past returns, NAVs, holdings and funds with no KID in the corpus get a fixed "not in the documents" answer instead of a guess.
- **Evaluation in CI:** lint, 40+ tests and a gold check of the computed comparisons on every push; a scheduled GitHub Actions job fetches the KIDs, starts Ollama on the runner and runs the full retrieval and answer evals.
- FastAPI (`POST /ask` and a one-page web front end at `/`), Docker, MIT licence.

## Result
On **20 fresh questions written after the system was frozen** (held-out 3, never used to decide a fix), graded by hand:

| Question type | Correct | What it checks |
|---|---|---|
| Facts about one fund | **10 / 10** | SRI, holding period, costs, fees, depositary, manager, product warnings |
| Comparisons and rankings | **3 / 3** | computed from the checked figures, every fund cited |
| Requests for personal advice refused | **3 / 3** | with no false refusals on the other 17 |
| "Not in the documents" when it should | **2 / 3** | missed: a fund that isn't in the corpus at all got an off-topic summary |
| Explanation question | **0 / 1** | answered in Chinese, mixing two scenarios |

Every answer cited the expected fund (citation coverage 1.00). The two misses are listed under *Limitations*; the Chinese answer led to a general guard (retry in the asked language, else "not found") added after this run, so this table is the score *before* it.

Retrieval finds the right fund every time (fund recall 1.00) and the right section 95–100% of the time. Answers take a median of 15–33 s per question on a laptop CPU, depending on load.

## How it works
```
question ─► advice guardrail ──(advice)──► fixed refusal + "talk to your banker"
               │
               ├─(past return / fund with no KID)──► fixed "not in the documents"
               │
               ├─(comparison)─► model parses → {fields, bounds, order} ─► Python filters the
               │                checked key-figures table ─► answer + one citation per fund
               │
               └─► retrieval (fund routing + bge-m3) ─► passages + key-figures line
                     ─► qwen2.5 answers in JSON ─► code maps citations to document/page
```

## Evaluation details
Three kinds of question sets, kept apart on purpose:
- **dev** (`data/eval/questions.csv`, 50 questions): used to find and fix problems, so its scores are optimistic.
- **held-out** sets (`heldout.csv`, `heldout2.csv`, `heldout3.csv`, 20 each): written later, frozen, and run once as the honest number. Once a set's failures have been studied it is "spent", and the next milestone gets a fresh one.
- **gold comparisons** (`compare_gold.csv`): the deterministic part (comparison routing, filters, sorting) checked on every push with no model.

How the evaluation runs:
- **On every push** (CI, no model, no KIDs): lint, unit tests and the gold comparison check.
- **Monthly and on demand** (GitHub Actions → *Eval*): fetches the KIDs from their public sources, starts Ollama on the runner, and runs the retrieval and answer evals. The metrics appear on the run page and as a JSON artifact; no KID text or answer leaves the runner. The runner has no GPU, so the 50 dev questions take about 80 minutes (132 s each).
- **Locally**: the same scripts, about 9× faster on a laptop.

Retrieval (24 KIDs, 29 questions, k = 5 per fund). "Tune" = the 20 questions used to tune the BM25 term map; "held-out" = 9 added afterwards.

| Retriever | Fund routing | Fund recall | Section hit (tune) | Section hit (held-out) |
|---|---|---|---|---|
| BM25 | no | 0.81 | 0.65 | 0.89 |
| BM25 | yes | 1.00 | 0.95 | 0.89 |
| Dense (bge-m3) | no | 0.98 | 0.90 | **1.00** |
| Dense (bge-m3) | yes | 1.00 | 0.95 | **1.00** |
| Hybrid (RRF) | no | 0.98 | 0.85 | 0.89 |
| Hybrid (RRF) | yes | 1.00 | 0.95 | 0.89 |


Answers over time (qwen2.5:7b). Automatic metrics, except "key fact", which is graded by hand because the automatic regex check twice passed a wrong answer.

| Set | Run | Refusal precision / recall | "Not in the documents" when it should | Cites the expected fund | Key fact correct | Median s / question |
|---|---|---|---|---|---|---|
| dev | first full run | 0.83 / 1.00 | 0.83 | 0.86 | – | 17 |
| dev | after fixes + computed comparisons | 1.00 / 1.00 | 1.00 | 0.95 | – | 15 |
| held-out | baseline (before computed comparisons) | 1.00 / 1.00 | 0.50 (n=2) | 0.86 | 0.79 | 18 |
| held-out | **end of M4** | **1.00 / 1.00** | **0.50** (n=2) | **1.00** | **0.93** (13/14, graded by hand) | 17 |
| dev | first CI run (GitHub runner, CPU) | 1.00 / 1.00 | 0.83 | 0.95 | – | 132 |
| held-out 2 | **end of M5** (fresh set, first run) | **1.00 / 1.00** | **0.33** (n=3) | **0.93** | **0.79** (11/14, graded by hand) | 17 |
| dev | after the M5 fixes | 1.00 / 1.00 | 0.83 | 1.00 | – | 15 |
| held-out 3 | **public number** (fresh set, first run) | **1.00 / 1.00** | **0.67** (n=3) | **1.00** | **0.93** (13/14, graded by hand) | 33 |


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
python scripts/eval_answers.py --set heldout3  # 20 frozen questions never used to tune anything: the honest score
uvicorn fund_doc_assistant.main:app   # demo page at http://localhost:8000, API at /docs
```
With Docker:
```bash
docker build -t fund-doc-assistant .
docker run -p 8000:8000 fund-doc-assistant
```
The image holds only the app: `/health`, `/` and `/docs` work as is, while `/ask` returns 503 until it can reach the built corpus and Ollama, e.g. `docker run -p 8000:8000 -v %cd%\data:/app/data -e FDA_DATA_DIR=/app/data -e OLLAMA_URL=http://host.docker.internal:11434 fund-doc-assistant` (CMD; use `$(pwd)` on Linux/macOS).

## Limitations & compliance
- **Educational portfolio project. Not investment advice.** Answers can be wrong; always check the official KID. The assistant informs; suitability is assessed by a bank under MiFID II.
- **Small, fixed corpus:** 24 KIDs read in December 2026. Three funds in the manifest have no KID yet (two Fidelity index funds and Amundi MSCI EM); questions about them get "no key information document in the corpus". A fund that isn't in the manifest at all is not recognised as such: the assistant may answer with a vague summary of other funds instead of saying it doesn't know it.
- **Comparison figures come from a hand-checked table** (`data/kid_fields.csv`). It must be re-checked when a KID is updated (usually once a year).
- **Performance-scenario tables** come out of the PDFs with scrambled columns, so scenario figures in free-text answers can mix holding periods.
- **Language:** answers sometimes slip from Catalan into Spanish, and long explanations twice came out in the wrong language (once in Chinese); a wrong-script answer is now retried once and otherwise replaced by "not found". In Catalan and Spanish comparison lines, fee descriptions from the figures table stay in English ("up to 4.50%…").
- **Edge cases still missed on the dev set:** a definition question ("What does an SRI of 5 mean?") can come back as "not found"; asked for current holdings, it describes the asset mix from the KID instead of saying holdings aren't in it.
- **Not reproducible to the byte:** the same model at temperature 0 gives slightly different answers on a different CPU or Ollama build; CI and laptop scores differ by one question.
- **Data and terms of use:** only public documents, linked to their official sources; the documents remain their issuers' property and are not redistributed (the repo ships a manifest and a fetch script). Evaluation outputs that contain KID text stay local and git-ignored.
- No personal data, no bank logos, no affiliation with any financial institution.

## License
[MIT](LICENSE)
