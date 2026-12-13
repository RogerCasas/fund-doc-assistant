"""
Meaning-based (dense) retrieval with a local embedding model served by Ollama.

PLAN
  BM25 matches words; it misses paraphrases ("can I lose everything?" vs "puede perder
  la totalidad de su inversión") and most cross-language questions. An embedding
  model maps question and chunk to vectors whose closeness reflects meaning, in any
  of our three languages. Ollama runs the model on the user's laptop, so this costs
  nothing and no KID text leaves the machine.
    - Embeddings of the chunks are cached in data/embeddings/<model>.json, keyed by a
      hash of the chunk text, so re-running only embeds new or changed chunks.
    - Similarity is cosine, computed in plain Python: 500 chunks × 1,024 numbers is
      well under a second, so no numpy or vector database is needed yet.
    - Some models expect a short instruction in front of the question (Qwen3) or a
      "query:"/"passage:" prefix (E5). QUERY_PREFIX holds those per model family.
"""

import hashlib
import json
import math
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path

from fund_doc_assistant.retrieve.bm25 import Hit

OLLAMA_URL = "http://localhost:11434/api/embed"
# bge-m3 from Ollama's library; the same model is on Hugging Face as
# "hf.co/gpustack/bge-m3-gguf" (useful when the Ollama CDN is blocked).
DEFAULT_MODEL = "bge-m3"

# GOAL:   give each model family the input format it was trained with.
# HOW:    match on the model name; documents get no prefix except for E5.
# RESULT: (query_prefix, document_prefix) for a model name.
QUERY_PREFIX: dict[str, tuple[str, str]] = {
    "qwen3-embedding": (
        "Instruct: Given a question about an investment fund, retrieve the passage of "
        "its key information document that answers it\nQuery: ",
        "",
    ),
    "e5": ("query: ", "passage: "),
}

Embedder = Callable[[list[str]], list[list[float]]]


def prefixes(model: str) -> tuple[str, str]:
    for family, pair in QUERY_PREFIX.items():
        if family in model:
            return pair
    return "", ""


# GOAL:   embed a batch of texts with Ollama.
# HOW:    POST {"model", "input": [...]} to /api/embed (urllib, no extra dependency).
# RESULT: one vector per text, in order. Raises if Ollama isn't running or the model
#         isn't pulled; the message says how to fix it.
def ollama_embedder(model: str = DEFAULT_MODEL, url: str = OLLAMA_URL) -> Embedder:
    def embed(texts: list[str]) -> list[list[float]]:
        body = json.dumps({"model": model, "input": texts}).encode()
        request = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return json.loads(response.read())["embeddings"]
        except urllib.error.HTTPError as error:
            if error.code == 404:  # Ollama is up but doesn't have this model
                raise RuntimeError(
                    f"Ollama has no model {model!r}. Run `ollama pull {model}` first."
                ) from error
            raise RuntimeError(f"Ollama embedding failed ({error}).") from error
        except OSError as error:
            raise RuntimeError(
                f"Ollama embedding failed ({error}). Is Ollama running, and did you "
                f"run `ollama pull {model}`?"
            ) from error

    return embed


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class DenseIndex:
    """Cosine search over chunk embeddings; same search() signature as BM25Index."""

    # GOAL:   have a vector for every chunk, reusing the cache where possible.
    # HOW:    look each chunk's text hash up in the cache file; embed the missing ones in
    #         batches; write the cache back (only entries for current chunks).
    # RESULT: self.vectors aligned with self.chunks.
    def __init__(
        self,
        chunks: list[dict[str, object]],
        embed: Embedder,
        model: str = DEFAULT_MODEL,
        cache_path: Path | None = None,
        fund_names: dict[str, str] | None = None,
        batch_size: int = 32,
    ) -> None:
        self.chunks = chunks
        self.embed = embed
        self.query_prefix, doc_prefix = prefixes(model)
        names = fund_names or {}
        # The fund name goes in front of the text, as in BM25, so a chunk "knows" its fund.
        texts = [
            f"{doc_prefix}{names.get(str(c['fund_id']), '')}\n{c['text']}".strip() for c in chunks
        ]
        keys = [text_hash(t) for t in texts]
        cache: dict[str, list[float]] = {}
        if cache_path and cache_path.exists():
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        missing = [i for i, k in enumerate(keys) if k not in cache]
        for start in range(0, len(missing), batch_size):
            batch = missing[start : start + batch_size]
            for i, vector in zip(batch, embed([texts[i] for i in batch]), strict=True):
                cache[keys[i]] = vector
        self.vectors = [cache[k] for k in keys]
        self.newly_embedded = len(missing)
        self._query_cache: dict[str, list[float]] = {}
        if cache_path and missing:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps({k: cache[k] for k in keys}), encoding="utf-8")

    # GOAL:   rank chunks by meaning.
    # HOW:    embed the (prefixed) question once (memoised), cosine against every allowed chunk.
    # RESULT: top_k hits, best first (scores are cosine similarities, -1..1).
    def search(self, query: str, top_k: int = 5, fund_ids: set[str] | None = None) -> list[Hit]:
        if query not in self._query_cache:  # routing searches once per named fund
            self._query_cache[query] = self.embed([self.query_prefix + query])[0]
        q = self._query_cache[query]
        hits = [
            Hit(chunk, cosine(q, vector))
            for chunk, vector in zip(self.chunks, self.vectors, strict=True)
            if not fund_ids or chunk["fund_id"] in fund_ids
        ]
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]
