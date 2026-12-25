"""Retrieval quality metrics and latency percentiles."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any


def recall_at_k(relevant: Sequence[str], retrieved: Sequence[str], k: int) -> float:
    """Fraction of relevant chunk IDs found in the first ``k`` results."""
    if k <= 0:
        return 0.0
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    hits = len(relevant_set.intersection(retrieved[:k]))
    return hits / len(relevant_set)


def mrr_at_k(relevant: Sequence[str], retrieved: Sequence[str], k: int) -> float:
    """Reciprocal rank of the first relevant result within the first ``k``."""
    relevant_set = set(relevant)
    if not relevant_set or k <= 0:
        return 0.0
    for rank, chunk_id in enumerate(retrieved[:k], start=1):
        if chunk_id in relevant_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(relevant: Sequence[str], retrieved: Sequence[str], k: int) -> float:
    """Binary-relevance nDCG@k with the usual ``log2(rank + 1)`` discount."""
    relevant_set = set(relevant)
    if not relevant_set or k <= 0:
        return 0.0
    dcg = 0.0
    for rank, chunk_id in enumerate(retrieved[:k], start=1):
        if chunk_id in relevant_set:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retrieval(
    queries: Sequence[Mapping[str, Any]],
    rankings: Mapping[str, Sequence[str]],
    mrr_k: int = 10,
) -> dict[str, Any]:
    """Aggregate Recall@5, Recall@10, MRR@10, and nDCG@10.

    Queries with an empty ``relevant_chunk_ids`` list (negative distractors)
    are excluded from the ranking averages and counted separately.
    """
    type_counts = Counter(str(query.get("query_type", "unknown")) for query in queries)
    positives = [query for query in queries if query.get("relevant_chunk_ids")]
    negatives = len(queries) - len(positives)

    if not positives:
        return {
            "positive_queries": 0,
            "negative_queries": negatives,
            "query_types": dict(sorted(type_counts.items())),
            "recall@5": 0.0,
            "recall@10": 0.0,
            "mrr@10": 0.0,
            "ndcg@10": 0.0,
        }

    recall5 = 0.0
    recall10 = 0.0
    mrr10 = 0.0
    ndcg10 = 0.0
    for query in positives:
        relevant = list(query["relevant_chunk_ids"])
        retrieved = list(rankings.get(str(query["id"]), []))
        recall5 += recall_at_k(relevant, retrieved, 5)
        recall10 += recall_at_k(relevant, retrieved, 10)
        mrr10 += mrr_at_k(relevant, retrieved, mrr_k)
        ndcg10 += ndcg_at_k(relevant, retrieved, 10)

    count = len(positives)
    return {
        "positive_queries": count,
        "negative_queries": negatives,
        "query_types": dict(sorted(type_counts.items())),
        "recall@5": recall5 / count,
        "recall@10": recall10 / count,
        "mrr@10": mrr10 / count,
        "ndcg@10": ndcg10 / count,
    }


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile; returns 0.0 for an empty input."""
    if not values:
        return 0.0
    if not 0.0 <= q <= 100.0:
        raise ValueError("percentile must be between 0 and 100")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * (q / 100.0)
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def latency_summary(values_ms: Sequence[float]) -> dict[str, float | int]:
    """Summarize millisecond samples with mean, p50, p95, p99, min, and max."""
    if not values_ms:
        return {
            "count": 0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
        }
    ordered = [float(value) for value in values_ms]
    return {
        "count": len(ordered),
        "mean_ms": sum(ordered) / len(ordered),
        "p50_ms": percentile(ordered, 50.0),
        "p95_ms": percentile(ordered, 95.0),
        "p99_ms": percentile(ordered, 99.0),
        "min_ms": min(ordered),
        "max_ms": max(ordered),
    }
