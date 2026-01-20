from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from .config import Thresholds
from .retrieve import Hit


@dataclass
class Decision:
    outcome: str                  # "ANSWER" | "ABSTAIN"
    selected: List[Hit]
    reason: str                   # "OK" | "CONSENSUS" | "LOW_SCORE" | "AMBIGUOUS" | "NO_RETRIEVAL"
    debug: Dict[str, Any]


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

    # Base gates (your original logic)
    top_ok = top1_score >= t.min_top_score

    gap = None
    gap_ok = True
    if top2 is not None:
        gap = top1_score - float(top2.score)
        gap_ok = gap >= t.min_gap

    # ---- NEW: Consensus rule (reduces false abstains) ----
    # If we have >=2 medium-confidence hits among top-3, treat that as "enough evidence"
    # even if dominance gap is small.
    #
    # Why 0.8? It allows "close scores" scenarios (process questions) while still
    # rejecting very weak retrieval (e.g., hallucination-prone).
    consensus_floor = t.min_top_score * 0.8
    topN = hits[:3]
    consensus_hits = [h for h in topN if float(h.score) >= consensus_floor]
    consensus_ok = len(consensus_hits) >= 2

    debug = {
        "top1": top1_score,
        "top2": top2_score,
        "gap": gap,
        "min_top_score": t.min_top_score,
        "min_gap": t.min_gap,
        "consensus_floor": consensus_floor,
        "consensus_k": len(consensus_hits),
        "consensus_scores": [float(h.score) for h in consensus_hits],
    }

    # If top1 itself is below threshold, we abstain no matter what.
    if not top_ok:
        return Decision(
            outcome="ABSTAIN",
            selected=[],
            reason="LOW_SCORE",
            debug=debug,
        )

    # If gap is strong, behave like before: answer with top1.
    if gap_ok:
        return Decision(
            outcome="ANSWER",
            selected=[top1],
            reason="OK",
            debug=debug,
        )

    # Gap is weak (ambiguous). Use consensus to decide.
    if consensus_ok:
        # Return 2 supporting hits (more helpful + reduces abstain)
        # Keep them in score order as they came in.
        selected = consensus_hits[:2]
        return Decision(
            outcome="ANSWER",
            selected=selected,
            reason="CONSENSUS",
            debug=debug,
        )

    return Decision(
        outcome="ABSTAIN",
        selected=[],
        reason="AMBIGUOUS",
        debug=debug,
    )
