import json
import uuid
from pathlib import Path
from typing import Dict, Any

TRACE_DIR = Path("trace")
TRACE_DIR.mkdir(parents=True, exist_ok=True)

def write_trace(payload: Dict[str, Any]) -> str:
    trace_id = uuid.uuid4().hex
    path = TRACE_DIR / f"{trace_id}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return trace_id
