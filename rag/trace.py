from __future__ import annotations
import json, time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import TRACES_DIR
from .retrieve import Hit
from .policy import Decision


def now_ts() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def write_trace(
    query: str,
    hits: List[Hit],
    decision: Decision,
    *,
    trace_id: Optional[str] = None,
) -> str:
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    trace_id = trace_id or now_ts()

    payload = {
        "trace_id": trace_id,
        "query": query,
        "created_at_unix": time.time(),
        "hits": [
            {
                "chunk_id": h.chunk_id,
                "doc_id": h.doc_id,
                "score": h.score,
                "text_preview": h.text[:180],
                "meta": h.meta,
            }
            for h in hits
        ],
        "decision": {
            "outcome": decision.outcome,
            "reason": decision.reason,
            "debug": decision.debug,
            "selected": [
                {"chunk_id": h.chunk_id, "doc_id": h.doc_id, "score": h.score}
                for h in decision.selected
            ],
        },
    }

    path = TRACES_DIR / f"trace_{trace_id}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return trace_id
