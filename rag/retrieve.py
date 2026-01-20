from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List
import numpy as np
import faiss

@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    text: str
    score: float
    meta: Dict[str, Any]

def dense_search(
    query_vec: np.ndarray,
    index: faiss.Index,
    docstore_rows: List[Dict[str, Any]],
    top_k: int = 8
) -> List[Hit]:
    if query_vec.ndim == 1:
        query_vec = query_vec.reshape(1, -1)

    scores, ids = index.search(query_vec.astype("float32"), top_k)
    scores = scores[0].tolist()
    ids = ids[0].tolist()

    hits: List[Hit] = []
    for s, idx in zip(scores, ids):
        if idx < 0 or idx >= len(docstore_rows):
            continue
        row = docstore_rows[idx]
        hits.append(Hit(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            text=row["text"],
            score=float(s),
            meta={"retriever":"dense", "row_index": idx}
        ))
    return hits
