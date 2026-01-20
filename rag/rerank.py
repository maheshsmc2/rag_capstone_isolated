from __future__ import annotations
from typing import List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .retrieve import Hit

def rerank_tfidf(query: str, hits: List[Hit]) -> List[Hit]:
    if not hits:
        return hits

    texts = [query] + [h.text for h in hits]
    vec = TfidfVectorizer(ngram_range=(1,2), min_df=1)
    X = vec.fit_transform(texts)
    sims = cosine_similarity(X[0:1], X[1:]).flatten()

    reranked = []
    for h, s in zip(hits, sims.tolist()):
        # combine: keep dense as primary, tfidf as secondary
        h.meta = dict(h.meta)
        h.meta["rerank_tfidf"] = float(s)
        reranked.append((h, 0.7*h.score + 0.3*float(s)))

    reranked.sort(key=lambda x: x[1], reverse=True)
    out: List[Hit] = []
    for h, combined in reranked:
        out.append(Hit(
            chunk_id=h.chunk_id,
            doc_id=h.doc_id,
            text=h.text,
            score=float(combined),
            meta=h.meta
        ))
    return out
