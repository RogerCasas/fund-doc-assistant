"""
Hybrid retrieval: combine BM25 (exact words) and dense (meaning) rankings.

PLAN
  The two retrievers fail on different questions: BM25 on paraphrases and other
  languages, dense on exact identifiers and rare terms. Reciprocal Rank Fusion (RRF)
  merges their rankings without having to put BM25 scores (0..∞) and cosine scores
  (-1..1) on one scale: each chunk gets sum(1 / (k + rank)) over the lists it
  appears in. k = 60 is the value from the original RRF paper and works well
  without tuning.
"""

from typing import Protocol

from fund_doc_assistant.retrieve.bm25 import Hit


class Retriever(Protocol):
    chunks: list[dict[str, object]]

    def search(self, query: str, top_k: int = 5, fund_ids: set[str] | None = None) -> list[Hit]: ...


# GOAL:   merge several ranked lists into one.
# HOW:    RRF over chunk ids; ties keep the order of the first list.
# RESULT: hits with RRF scores, best first.
def rrf(rankings: list[list[Hit]], k: int = 60) -> list[Hit]:
    scores: dict[str, float] = {}
    chunk_by_id: dict[str, dict[str, object]] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            cid = str(hit.chunk["chunk_id"])
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            chunk_by_id.setdefault(cid, hit.chunk)
    ordered = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return [Hit(chunk_by_id[cid], scores[cid]) for cid in ordered]


class HybridIndex:
    """BM25 + dense with RRF; same search() signature as the single retrievers."""

    def __init__(self, retrievers: list[Retriever], depth: int = 20) -> None:
        self.retrievers = retrievers
        self.chunks = retrievers[0].chunks
        self.depth = depth  # how far down each list we look before fusing

    # GOAL:   rank with both retrievers and fuse.
    # HOW:    take the top `depth` of each (same fund filter), RRF, cut to top_k.
    # RESULT: top_k hits, best first.
    def search(self, query: str, top_k: int = 5, fund_ids: set[str] | None = None) -> list[Hit]:
        rankings = [r.search(query, top_k=self.depth, fund_ids=fund_ids) for r in self.retrievers]
        return rrf(rankings)[:top_k]
