"""Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from collections.abc import Sequence

from .config import DEFAULT_RRF_K


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k: int = DEFAULT_RRF_K,
    weights: Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    """Merge ranked ID lists with ``score(d) = sum(weight / (k + rank))``.

    Ranks start at 1. Duplicate IDs inside one ranking are counted once at
    their first position. Ties are broken by chunk ID so results are stable.
    """
    if not isinstance(k, int) or k < 0:
        raise ValueError("RRF k must be a non-negative integer")
    if weights is not None and len(weights) != len(rankings):
        raise ValueError("weights must have one entry per ranking")
    if weights is None:
        weights = [1.0] * len(rankings)

    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights):
        seen: set[str] = set()
        for rank, doc_id in enumerate(ranking, start=1):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + float(weight) / (k + rank)

    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
