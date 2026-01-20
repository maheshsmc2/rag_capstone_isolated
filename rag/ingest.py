from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

@dataclass
class Doc:
    doc_id: str
    title: str
    text: str

def load_jsonl(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows

def load_corpus(path: Path) -> List[Doc]:
    rows = load_jsonl(path)
    docs: List[Doc] = []
    for r in rows:
        docs.append(Doc(
            doc_id=str(r["doc_id"]).strip(),
            title=str(r.get("title","")).strip(),
            text=str(r.get("text","")).strip()
        ))
    return docs
