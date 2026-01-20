from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

ARTIFACTS_DIR = Path("artifacts")
RUNS_DIR = Path("runs")
TRACES_DIR = Path("traces")
DATA_DIR = Path("data")

CORPUS_PATH = DATA_DIR / "corpus.jsonl"
EVAL_PATH = DATA_DIR / "eval.jsonl"

DOCSTORE_PATH = ARTIFACTS_DIR / "docstore.jsonl"
FAISS_INDEX_PATH = ARTIFACTS_DIR / "faiss.index"
META_PATH = ARTIFACTS_DIR / "meta.json"

DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

@dataclass(frozen=True)
class Thresholds:
    min_top_score: float = 0.25
    min_gap: float = 0.04   # ↑ from 0.02

    max_false_answer_rate: float = 0.02
    max_false_abstain_rate: float = 0.12
    min_hit_at_1: float = 0.55
    max_mean_rank: float = 3.5



