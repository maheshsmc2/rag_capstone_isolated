from __future__ import annotations
from dataclasses import dataclass
from typing import List

@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    start: int
    end: int

def chunk_text(doc_id: str, text: str, *, chunk_size: int = 450, overlap: int = 80) -> List[Chunk]:
    text = text.strip()
    if not text:
        return []

    chunks: List[Chunk] = []
    n = len(text)
    i = 0
    idx = 0
    while i < n:
        j = min(n, i + chunk_size)
        chunk = text[i:j].strip()
        if chunk:
            chunks.append(Chunk(
                chunk_id=f"{doc_id}__c{idx}",
                doc_id=doc_id,
                text=chunk,
                start=i,
                end=j
            ))
            idx += 1
        if j == n:
            break
        i = max(0, j - overlap)
    return chunks
