from __future__ import annotations
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
import faiss

from .config import ARTIFACTS_DIR, DOCSTORE_PATH, FAISS_INDEX_PATH, META_PATH
from .chunk import Chunk

def save_docstore(chunks: List[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            row = {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "text": c.text,
                "start": c.start,
                "end": c.end,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    # embeddings already normalized: use inner product == cosine
    dim = int(embeddings.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index

def save_faiss(index: faiss.Index, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))

def save_meta(meta: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

def load_docstore(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def load_faiss(path: Path) -> faiss.Index:
    return faiss.read_index(str(path))

def load_meta(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
