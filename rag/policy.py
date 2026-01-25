from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from .config import Thresholds
from .retrieve import Hit




@dataclass
class Decision:
    outcome: str  # "ANSWER" | "ABSTAIN"
    selected: List[Hit]
    reason: str   # "OK" | "CONSENSUS" | "LOW_SCORE" | "AMBIGUOUS" | "NO_RETRIEVAL"
    debug: Dict[str, Any]


def same_family(a: str, b: str) -> bool:
    """Very small topic-consistency heuristic based on doc_id prefix."""
    return a.split("_", 1)[0] == b.split("_", 1)[0]


def decide(hits: List[Hit], t: Thresholds) -> Decision:
    

    """
    Policy goal:
    - Abstain when evidence is weak or ambiguous.
    - But avoid over-abstaining for "process / guidance" queries that often retrieve
      multiple medium-strength chunks with similar scores (low dominance gap).

    Invariant:
    - outcome="ANSWER" only when selected is non-empty.
    """
    if not hits:
        return Decision(
            outcome="ABSTAIN",
            selected=[],
            reason="NO_RETRIEVAL",
            debug={"top1": None, "top2": None, "gap": None, "consensus_k": 0},
        )

    top1 = hits[0]
    top2 = hits[1] if len(hits) > 1 else None

    top1_score = float(top1.score)
    top2_score = float(top2.score) if top2 is not None else None

    # Base gate 1: minimum top score
    top_ok = top1_score >= t.min_top_score

    # Base gate 2: dominance gap (top1 - top2)
    gap = None
    gap_ok = True
    if top2 is not None:
        gap = top1_score - float(top2.score)
        gap_ok = gap >= t.min_gap

    # ---- Consensus rule (reduces false abstains) ----
    # If we have >=2 medium-confidence hits among top-3, treat that as "enough evidence"
    # even if dominance gap is small. This is useful for process/guidance questions.
    consensus_floor = t.min_top_score * 0.8
    topN = hits[:3]
    consensus_hits = [h for h in topN if float(h.score) >= consensus_floor]
    consensus_ok = len(consensus_hits) >= 2

    debug: Dict[str, Any] = {
        "top1": top1_score,
        "top2": top2_score,
        "gap": gap,
        "min_top_score": t.min_top_score,
        "min_gap": t.min_gap,
        "consensus_floor": consensus_floor,
        "consensus_k": len(consensus_hits),
        "consensus_scores": [float(h.score) for h in consensus_hits],
    }

    # If top1 itself is below threshold, abstain no matter what.
    if not top_ok:
        return Decision(
            outcome="ABSTAIN",
            selected=[],
            reason="LOW_SCORE",
            debug=debug,
        )

    # If dominance gap is strong, answer with top1.
    if gap_ok:
        return Decision(
            outcome="ANSWER",
            selected=[top1],
            reason="OK",
            debug=debug,
        )

    # Gap is weak (ambiguous). Use consensus + family consistency guard.
    if consensus_ok:
        a, b = consensus_hits[0], consensus_hits[1]
        family_ok = (a.doc_id == b.doc_id) or same_family(a.doc_id, b.doc_id)
        debug.update({"family_ok": family_ok, "family_a": a.doc_id, "family_b": b.doc_id})

        if family_ok:
            return Decision(
                outcome="ANSWER",
                selected=[a, b],
                reason="CONSENSUS",
                debug=debug,
            )

        # Not topically consistent -> treat as ambiguous
        return Decision(
            outcome="ABSTAIN",
            selected=[],
            reason="AMBIGUOUS",
            debug=debug,
        )

    # Final fallback: ambiguous and no consensus
    return Decision(
        outcome="ABSTAIN",
        selected=[],
        reason="AMBIGUOUS",
        debug=debug,
    )
