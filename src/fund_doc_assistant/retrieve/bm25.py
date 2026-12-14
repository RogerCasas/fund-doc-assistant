"""
Lexical retrieval with Okapi BM25, written out in plain Python.

PLAN
  KID questions are full of exact terms that embeddings blur: ISINs, "SRI", "RHP",
  fund names, "comisión de gestión". BM25 catches those, and later a dense retriever
  adds paraphrase matching (hybrid search). The corpus is small (~25 funds × ~15
  chunks), so an in-memory index needs no extra dependency and is easy to read.
  Each chunk is indexed together with its fund's name, so "costs of Cobas Renta"
  finds Cobas Renta's cost chunk even though the name isn't repeated in that chunk.
  The query language (CA/ES/EN) can differ from the document language; a small
  term map bridges the most common KID vocabulary until embeddings take over.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass

from fund_doc_assistant.ingest.chunk import normalise

# GOAL:   drop words that carry no meaning for retrieval, in the three query languages.
# HOW:    a short hand-written list; normalised (no accents) like the tokens.
# RESULT: "what is the risk of the fund" → ["risk", "fund"]-like token lists.
STOPWORDS = set(
    """
    a al als amb de del dels el els en es i la las les lo los o per que qui se si un una
    uns unes y con por para su sus como mas pero este esta estos estas ese esa ha han
    the of and or to in on for is are be it its this that with what which how do does
    can i my me an at by from as if not no quin quina quins quines quan quant es com
    """.split()
)

# GOAL:   let a Catalan or English question match a Spanish KID (and vice versa).
# HOW:    map a few frequent query terms to the words KIDs actually use; the mapped
#         terms are added to the query, never replacing the original ones.
# RESULT: "risc" also searches "riesgo"/"risk"; "comissions" also "costes"/"costs".
SYNONYMS: dict[str, list[str]] = {
    "risc": ["riesgo", "risk"],
    "riesgo": ["risk"],
    "risk": ["riesgo"],
    "sri": ["indicador", "riesgo", "risk", "indicator", "clase", "escala"],
    "cost": ["costes", "costs"],
    "costos": ["costes", "costs"],
    "costes": ["costs"],
    "costs": ["costes"],
    "comissio": ["comision", "costes", "costs"],
    "comissions": ["comision", "costes", "costs"],
    "comisiones": ["comision", "costes", "costs"],
    "fees": ["costes", "costs", "comision"],
    "rhp": ["periodo", "mantenimiento", "recomendado", "holding", "period"],
    "termini": ["periodo", "mantenimiento", "holding"],
    "mantenir": ["mantener", "mantenimiento", "hold"],
    "reclamar": ["reclamar", "complain"],
    "reclamacio": ["reclamar", "complain"],
    "complaint": ["reclamar", "reclamacion"],
    "objectiu": ["objetivo", "objective"],
    "objective": ["objetivo"],
    "escenaris": ["escenarios", "scenarios"],
    "rendibilitat": ["rentabilidad", "return"],
    "fons": ["fondo", "fund"],
    "scenario": ["escenario"],
    "escenari": ["escenario"],
    "stress": ["tension"],
    "estres": ["tension"],
    "retail": ["minorista"],
    "investor": ["inversor"],
    "inversor": ["investor"],
    "intended": ["dirigido"],
    "index": ["indice"],
    "indice": ["index"],
    "divisa": ["currency", "moneda"],
    "currency": ["divisa", "moneda"],
    "depositary": ["depositario"],
    "dipositari": ["depositario"],
}

TOKEN_RE = re.compile(r"[a-z0-9]+")


# GOAL:   turn text into comparable terms.
# HOW:    normalise (lowercase, no accents), split on non-alphanumerics, drop stopwords
#         and one-letter tokens. ISINs survive as one token ("es0119199000").
# RESULT: list of terms.
def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(normalise(text)) if len(t) > 1 and t not in STOPWORDS]


# GOAL:   add cross-language variants to a tokenised query.
# HOW:    look each term up in SYNONYMS; keep originals first.
# RESULT: the expanded term list (duplicates removed, order kept).
def expand(terms: list[str]) -> list[str]:
    out = list(terms)
    for term in terms:
        out.extend(SYNONYMS.get(term, []))
    return list(dict.fromkeys(out))


@dataclass(frozen=True)
class Hit:
    chunk: dict[str, object]
    score: float


class BM25Index:
    """In-memory BM25 over chunk dicts (as written by scripts/build_chunks.py)."""

    # GOAL:   precompute what BM25 needs: term frequencies per chunk, document
    #         frequencies, average length.
    # HOW:    one pass over the chunks; the indexed text is "<fund name> <chunk text>".
    # RESULT: an index ready for search(); k1/b are the usual defaults.
    def __init__(
        self,
        chunks: list[dict[str, object]],
        fund_names: dict[str, str] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.chunks = chunks
        self.k1, self.b = k1, b
        names = fund_names or {}
        self.tf: list[Counter[str]] = []
        for chunk in chunks:
            text = f"{names.get(str(chunk['fund_id']), '')} {chunk['text']}"
            self.tf.append(Counter(tokenize(text)))
        self.lengths = [sum(c.values()) for c in self.tf]
        self.avg_len = sum(self.lengths) / max(len(self.lengths), 1)
        self.df: Counter[str] = Counter()
        for counts in self.tf:
            self.df.update(counts.keys())

    # GOAL:   how informative is a term? Rare terms (an ISIN) weigh more than common ones.
    # HOW:    BM25's smoothed IDF, always positive.
    # RESULT: a float weight.
    def idf(self, term: str) -> float:
        n, df = len(self.tf), self.df.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    # GOAL:   rank chunks for a question.
    # HOW:    expand the query, sum BM25 term scores per chunk; optionally keep only
    #         some funds (e.g. after the question named a fund).
    # RESULT: the top_k hits, best first; chunks with score 0 are left out.
    def search(self, query: str, top_k: int = 5, fund_ids: set[str] | None = None) -> list[Hit]:
        terms = expand(tokenize(query))
        hits = []
        for i, counts in enumerate(self.tf):
            if fund_ids and self.chunks[i]["fund_id"] not in fund_ids:
                continue
            score = 0.0
            for term in terms:
                f = counts.get(term, 0)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
                    score += self.idf(term) * f * (self.k1 + 1) / norm
            if score > 0:
                hits.append(Hit(self.chunks[i], score))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]
