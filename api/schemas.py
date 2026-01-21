from pydantic import BaseModel
from typing import List, Dict, Any, Optional


class QueryRequest(BaseModel):
    query: str
    top_k: int = 8


class Hit(BaseModel):
    doc_id: Optional[str] = None
    chunk_id: Optional[str] = None
    score: Optional[float] = None
    preview: Optional[str] = None


class QueryResponse(BaseModel):
    trace_id: str

    query: str
    outcome: str          # ANSWER | ABSTAIN
    reason: str

    debug: Optional[Dict[str, Any]] = None

    topk: List[Hit]
    selected: List[Hit]
    selected_doc_id: Optional[str] = None

    thresholds: Dict[str, float]
    timing_ms: Dict[str, float]
