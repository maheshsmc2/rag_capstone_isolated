from __future__ import annotations
from typing import List, Optional
from .retrieve import Hit


def hit_at_k(hits: List[Hit], expected_doc_id: Optional[str], k: int) -> int:
    """1 if expected_doc_id appears in top-k doc_ids, else 0."""
    if not expected_doc_id:
        return 0
    k = max(1, int(k))
    top_doc_ids = [h.doc_id for h in hits[:k]]
    return 1 if expected_doc_id in top_doc_ids else 0


def mean_rank(hits: List[Hit], expected_doc_id: Optional[str]) -> float:
    """1-indexed rank of expected_doc_id; inf if not found or expected_doc_id missing."""
    if not expected_doc_id:
        return float("inf")
    doc_ids = [h.doc_id for h in hits]
    try:
        return float(doc_ids.index(expected_doc_id) + 1)
    except ValueError:
        return float("inf")
