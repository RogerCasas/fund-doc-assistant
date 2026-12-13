"""
Build a retriever by name, so scripts and the API share one setup.

PLAN
  "bm25" needs nothing else; "dense" and "hybrid" need Ollama running with the
  embedding model pulled. Chunk embeddings are cached per model under
  data/embeddings/, so only the first run is slow.
"""

from pathlib import Path

from fund_doc_assistant.retrieve.bm25 import BM25Index
from fund_doc_assistant.retrieve.dense import DEFAULT_MODEL, DenseIndex, Embedder, ollama_embedder
from fund_doc_assistant.retrieve.hybrid import HybridIndex, Retriever

KINDS = ("bm25", "dense", "hybrid")


# GOAL:   one call that returns a ready retriever.
# HOW:    build BM25 and/or the dense index (with its cache) and wrap them as asked.
# RESULT: an object with .chunks and .search(query, top_k, fund_ids).
def build_retriever(
    kind: str,
    chunks: list[dict[str, object]],
    fund_names: dict[str, str],
    data_dir: Path,
    model: str = DEFAULT_MODEL,
    embed: Embedder | None = None,
) -> Retriever:
    if kind not in KINDS:
        raise ValueError(f"unknown retriever {kind!r}; choose from {KINDS}")
    bm25 = BM25Index(chunks, fund_names=fund_names)
    if kind == "bm25":
        return bm25
    cache = data_dir / "embeddings" / f"{model.replace(':', '_').replace('/', '_')}.json"
    dense = DenseIndex(
        chunks,
        embed or ollama_embedder(model),
        model=model,
        cache_path=cache,
        fund_names=fund_names,
    )
    return dense if kind == "dense" else HybridIndex([bm25, dense])
