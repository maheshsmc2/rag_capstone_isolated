from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from .config import RUNS_DIR, Thresholds


def load_eval(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _is_answer(r: Dict[str, Any]) -> bool:
    """
    Robust definition of "ANSWER" used for evaluation.

    We do NOT trust r["outcome"] because it's easy to get out-of-sync
    (e.g., outcome="ANSWER" but selected_doc_id=None).
    """
    # Newer format: selected_doc_id
    sel = r.get("selected_doc_id")
    if isinstance(sel, str) and sel.strip():
        return True

    # Some formats: selected list (list of dicts or strings)
    selected = r.get("selected")
    if isinstance(selected, list) and len(selected) > 0:
        return True

    # If nothing selected, treat as abstain
    return False


def ship_gate(summary: Dict[str, Any], t: Thresholds) -> Dict[str, Any]:
    ship = True
    reasons: List[str] = []

    if summary["false_answer_rate"] > t.max_false_answer_rate:
        ship = False
        reasons.append("FALSE_ANSWER_RATE_TOO_HIGH")

    if summary["false_abstain_rate"] > t.max_false_abstain_rate:
        ship = False
        reasons.append("FALSE_ABSTAIN_RATE_TOO_HIGH")

    if summary["hit_at_1"] < t.min_hit_at_1:
        ship = False
        reasons.append("HIT_AT_1_TOO_LOW")

    if summary["mean_rank"] > t.max_mean_rank:
        ship = False
        reasons.append("MEAN_RANK_TOO_HIGH")

    return {"ship": ship, "reasons": reasons}


def run_eval(per_query: List[Dict[str, Any]], t: Thresholds) -> Dict[str, Any]:
    total = len(per_query)

    hit1 = sum(int(r.get("hit@1", 0)) for r in per_query)
    hit5 = sum(int(r.get("hit@5", 0)) for r in per_query)

    # mean_rank may be "inf" string / None in some outputs; normalize safely
    ranks: List[float] = []
    for r in per_query:
        mr = r.get("mean_rank")
        try:
            if mr is None:
                continue
            mr_f = float(mr)
            if mr_f != float("inf"):
                ranks.append(mr_f)
        except Exception:
            continue

    mean_r = (sum(ranks) / len(ranks)) if ranks else float("inf")

    # expected_doc_id == None means question is unanswerable => should ABSTAIN
    should_answer = [r for r in per_query if r.get("expected_doc_id") is not None]
    should_abstain = [r for r in per_query if r.get("expected_doc_id") is None]

    # False abstain: should answer, but model did not select anything
    false_abstain = sum(1 for r in should_answer if not _is_answer(r))

    # False answer: should abstain, but model selected something
    false_answer = sum(1 for r in should_abstain if _is_answer(r))

    false_abstain_rate = (false_abstain / len(should_answer)) if should_answer else 0.0
    false_answer_rate = (false_answer / len(should_abstain)) if should_abstain else 0.0

    summary: Dict[str, Any] = {
        "total": total,
        "hit_at_1": (hit1 / total) if total else 0.0,
        "hit_at_5": (hit5 / total) if total else 0.0,
        "mean_rank": mean_r,
        "false_abstain_rate": false_abstain_rate,
        "false_answer_rate": false_answer_rate,
        "thresholds": asdict(t),
    }
    summary.update(ship_gate(summary, t))
    return summary


def write_run(per_query: List[Dict[str, Any]], summary: Dict[str, Any]) -> Path:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    run_id = time.strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "per_query.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in per_query) + "\n",
        encoding="utf-8",
    )
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return run_dir


def main() -> None:
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--artifacts", type=str, required=True)
    parser.add_argument("--out", type=str, default="", help="Optional output run dir name (else timestamp).")
    args = parser.parse_args()

    t = Thresholds()
    eval_rows = load_eval(Path(args.data))

    # ---- IMPORTANT: produce per_query by running your pipeline ----
    # You already have code that generates per-query rows (since runs/* exists).
    # We will plug that function here once we locate it.
    per_query = build_per_query(eval_rows=eval_rows, artifacts_dir=Path(args.artifacts), t=t)
    # --------------------------------------------------------------

    summary = run_eval(per_query, t)
    run_dir = write_run(per_query, summary)

    print(f"[eval] wrote run to: {run_dir}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

