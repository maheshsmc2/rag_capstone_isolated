from __future__ import annotations

import argparse
import json
from typing import List, Dict, Any, Optional

from .config import (
    CORPUS_PATH,
    EVAL_PATH,
    DOCSTORE_PATH,
    FAISS_INDEX_PATH,
    META_PATH,
    DEFAULT_EMBED_MODEL,
    Thresholds,
)

from .ingest import load_corpus
from .chunk import chunk_text
from .embed import embed_texts
from .index import (
    save_docstore,
    build_faiss_index,
    save_faiss,
    save_meta,
    load_docstore,
    load_faiss,
    load_meta,
)
from .retrieve import dense_search
from .rerank import rerank_tfidf
from .policy import decide
from .trace import write_trace
from .eval import load_eval, run_eval, write_run
from .metrics import hit_at_k, mean_rank


def cmd_build(args: argparse.Namespace) -> None:
    docs = load_corpus(CORPUS_PATH)

    chunks = []
    for d in docs:
        chunks.extend(
            chunk_text(
                d.doc_id,
                f"{d.title}\n\n{d.text}",
                chunk_size=args.chunk_size,
                overlap=args.overlap,
            )
        )

    save_docstore(chunks, DOCSTORE_PATH)

    texts = [c.text for c in chunks]
    emb = embed_texts(texts, args.embed_model)
    index = build_faiss_index(emb)
    save_faiss(index, FAISS_INDEX_PATH)

    meta = {
        "embed_model": args.embed_model,
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "num_chunks": len(chunks),
    }
    save_meta(meta, META_PATH)

    print(f"Built {len(chunks)} chunks.")
    print(f"Saved: {DOCSTORE_PATH}, {FAISS_INDEX_PATH}, {META_PATH}")


def _load_runtime():
    docstore = load_docstore(DOCSTORE_PATH)
    index = load_faiss(FAISS_INDEX_PATH)
    meta = load_meta(META_PATH)
    return docstore, index, meta


def _selected_payload(selected) -> List[Dict[str, Any]]:
    """Normalize selected hits to a JSON-safe list."""
    out: List[Dict[str, Any]] = []
    for h in selected or []:
        out.append(
            {
                "doc_id": getattr(h, "doc_id", None),
                "chunk_id": getattr(h, "chunk_id", None),
                "score": getattr(h, "score", None),
                "preview": (getattr(h, "text", "") or "")[:240],
            }
        )
    return out


def _selected_doc_id(selected_payload: List[Dict[str, Any]]) -> Optional[str]:
    if not selected_payload:
        return None
    did = selected_payload[0].get("doc_id")
    return str(did) if did else None


def _normalize_outcome(outcome: str, selected_payload: List[Dict[str, Any]]) -> str:
    """
    Enforce invariant:
      - ANSWER implies we actually selected something
      - otherwise ABSTAIN
    """
    if selected_payload:
        return "ANSWER"
    return "ABSTAIN"


def cmd_query(args: argparse.Namespace) -> None:
    docstore, index, meta = _load_runtime()

    qvec = embed_texts([args.query], meta["embed_model"])
    hits = dense_search(qvec, index, docstore, top_k=args.top_k)

    if args.rerank:
        hits = rerank_tfidf(args.query, hits)

    t = Thresholds()
    decision = decide(hits, t)

    selected = _selected_payload(decision.selected)
    outcome = _normalize_outcome(decision.outcome, selected)
    selected_doc_id = _selected_doc_id(selected)

    trace_path = write_trace(args.query, hits, decision)

    print(
        json.dumps(
            {
                "query": args.query,
                "outcome": outcome,
                "reason": decision.reason,
                "debug": decision.debug,
                "selected": selected,
                "selected_doc_id": selected_doc_id,
                "trace": str(trace_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def cmd_eval(args: argparse.Namespace) -> None:
    docstore, index, meta = _load_runtime()
    eval_rows = load_eval(EVAL_PATH)

    t = Thresholds()
    per_query: List[Dict[str, Any]] = []

    for row in eval_rows:
        q = row["query"]
        expected = row.get("expected_doc_id", None)

        qvec = embed_texts([q], meta["embed_model"])
        hits = dense_search(qvec, index, docstore, top_k=args.top_k)

        if args.rerank:
            hits = rerank_tfidf(q, hits)

        decision = decide(hits, t)

        selected = _selected_payload(decision.selected)
        outcome = _normalize_outcome(decision.outcome, selected)
        selected_doc_id = _selected_doc_id(selected)

        h1 = hit_at_k(hits, expected, 1)
        h5 = hit_at_k(hits, expected, 5)
        mr = mean_rank(hits, expected)

        per_query.append(
            {
                "query": q,
                "expected_doc_id": expected,
                "outcome": outcome,
                "reason": decision.reason,
                "selected": selected,
                "selected_doc_id": selected_doc_id,
                "hit@1": h1,
                "hit@5": h5,
                "mean_rank": mr if mr != float("inf") else "inf",
                "top1": hits[0].score if hits else None,
                "top2": hits[1].score if len(hits) > 1 else None,
            }
        )

    # Convert "inf" back to float("inf") for calculations
    per_query_calc: List[Dict[str, Any]] = []
    for r in per_query:
        rc = dict(r)
        rc["mean_rank"] = float("inf") if rc["mean_rank"] == "inf" else float(rc["mean_rank"])
        per_query_calc.append(rc)

    summary = run_eval(per_query_calc, t)
    run_dir = write_run(per_query, summary)

    print(json.dumps({"run_dir": str(run_dir), "summary": summary}, ensure_ascii=False, indent=2))


def run_query(
    query: str,
    top_k: int = 8,
    rerank: bool = False,
) -> Dict[str, Any]:
    """
    Phase 6 API entrypoint.
    Thin wrapper around the existing CLI query path.
    Returns a JSON-serializable dict (does not print).
    """
    docstore, index, meta = _load_runtime()

    qvec = embed_texts([query], meta["embed_model"])
    hits = dense_search(qvec, index, docstore, top_k=top_k)

    if rerank:
        hits = rerank_tfidf(query, hits)

    t = Thresholds()
    decision = decide(hits, t)

    selected = _selected_payload(decision.selected)
    outcome = _normalize_outcome(decision.outcome, selected)
    selected_doc_id = _selected_doc_id(selected)

    trace_path = write_trace(query, hits, decision)

    return {
        "query": query,
        "outcome": outcome,
        "reason": decision.reason,
        "debug": decision.debug,
        "selected": selected,
        "selected_doc_id": selected_doc_id,
        "trace": str(trace_path),
        "topk": [
            {
                "doc_id": getattr(h, "doc_id", None),
                "chunk_id": getattr(h, "chunk_id", None),
                "score": getattr(h, "score", None),
                "preview": (getattr(h, "text", "") or "")[:240],
            }
            for h in (hits or [])
        ],
        "thresholds": {
            "min_top_score": float(getattr(t, "min_top_score")),
            "min_gap": float(getattr(t, "min_gap")),
        },
        "timing_ms": {},
    }


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    b.add_argument("--chunk-size", type=int, default=450)
    b.add_argument("--overlap", type=int, default=80)
    b.set_defaults(func=cmd_build)

    q = sub.add_parser("query")
    q.add_argument("query")
    q.add_argument("--top-k", type=int, default=8)
    q.add_argument("--rerank", action="store_true")
    q.set_defaults(func=cmd_query)

    e = sub.add_parser("eval")
    e.add_argument("--top-k", type=int, default=8)
    e.add_argument("--rerank", action="store_true")
    e.set_defaults(func=cmd_eval)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
