import math

import pytest

from tiny_rag.fusion import reciprocal_rank_fusion
from tiny_rag.metrics import (
    evaluate_retrieval,
    latency_summary,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
)


def test_rrf_exact_scores_and_order_with_k_60():
    lexical = ["a", "b", "c", "d"]
    dense = ["c", "a", "e"]
    fused = reciprocal_rank_fusion([lexical, dense], k=60)
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert scores["b"] == pytest.approx(1 / 62)
    assert scores["d"] == pytest.approx(1 / 64)
    assert scores["e"] == pytest.approx(1 / 63)
    assert [doc_id for doc_id, _score in fused] == ["a", "c", "b", "e", "d"]


def test_rrf_handles_empty_lists_duplicates_weights_and_ties():
    assert reciprocal_rank_fusion([[], []]) == []
    # Duplicate within one ranking only counts at the first position.
    assert reciprocal_rank_fusion([["x", "x"], ["y"]], k=60) == sorted(
        [("x", 1 / 61), ("y", 1 / 61)], key=lambda item: item[0]
    )
    weighted = dict(reciprocal_rank_fusion([["x"], ["y"]], k=60, weights=[2.0, 1.0]))
    assert weighted["x"] == pytest.approx(2 / 61)
    assert weighted["y"] == pytest.approx(1 / 61)
    assert reciprocal_rank_fusion([["b"], ["a"]], k=60) == [
        ("a", pytest.approx(1 / 61)),
        ("b", pytest.approx(1 / 61)),
    ]
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], weights=[1.0, 2.0])
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=-1)


def test_recall_mrr_and_ndcg_values():
    relevant = ["x"]
    retrieved = ["a", "x", "b"]
    assert recall_at_k(relevant, retrieved, 1) == 0.0
    assert recall_at_k(relevant, retrieved, 5) == 1.0
    assert mrr_at_k(relevant, retrieved, 10) == pytest.approx(0.5)
    assert mrr_at_k(relevant, ["a", "b"], 10) == 0.0
    assert ndcg_at_k(relevant, retrieved, 10) == pytest.approx(1.0 / math.log2(3))
    assert ndcg_at_k(relevant, ["x", "a"], 10) == pytest.approx(1.0)
    multi = ["x", "y"]
    assert recall_at_k(multi, ["x", "z", "y"], 3) == 1.0
    assert recall_at_k(multi, ["x", "z"], 3) == 0.5
    expected_dcg = 1.0 + 1.0 / math.log2(4)
    expected_idcg = 1.0 + 1.0 / math.log2(3)
    assert ndcg_at_k(multi, ["x", "z", "y"], 10) == pytest.approx(
        expected_dcg / expected_idcg
    )


def test_evaluate_retrieval_excludes_negatives_from_ranking_metrics():
    queries = [
        {"id": "q1", "query_type": "lexical", "relevant_chunk_ids": ["a"]},
        {"id": "q2", "query_type": "semantic", "relevant_chunk_ids": ["b"]},
        {"id": "q3", "query_type": "semantic", "relevant_chunk_ids": ["c"]},
        {"id": "q4", "query_type": "negative", "relevant_chunk_ids": []},
    ]
    rankings = {
        "q1": ["a", "x"],
        "q2": ["x", "b"],
        "q3": ["x", "y"],
        "q4": ["anything"],
    }
    result = evaluate_retrieval(queries, rankings)
    assert result["positive_queries"] == 3
    assert result["negative_queries"] == 1
    assert result["query_types"] == {"lexical": 1, "negative": 1, "semantic": 2}
    assert result["recall@5"] == pytest.approx(2 / 3)
    assert result["recall@10"] == pytest.approx(2 / 3)
    assert result["mrr@10"] == pytest.approx((1.0 + 0.5 + 0.0) / 3)
    assert result["ndcg@10"] == pytest.approx((1.0 + 1 / math.log2(3) + 0.0) / 3)


def test_percentiles_and_latency_summary():
    assert percentile([], 95) == 0.0
    assert percentile([5.0], 99) == 5.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == pytest.approx(2.5)
    assert percentile([1.0, 2.0, 3.0, 4.0], 100) == 4.0
    summary = latency_summary([1.0, 2.0, 3.0, 4.0, 5.0])
    assert summary["count"] == 5
    assert summary["mean_ms"] == pytest.approx(3.0)
    assert summary["p50_ms"] == pytest.approx(3.0)
    assert summary["min_ms"] == 1.0
    assert summary["max_ms"] == 5.0
    assert latency_summary([])["count"] == 0
