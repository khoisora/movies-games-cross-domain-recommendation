"""Tests for recommendation evaluation metrics."""

import pytest

from ml.evaluation.metrics import (
    aggregate_metrics,
    average_precision_at_k,
    compute_all_metrics,
    hit_rate_at_k,
    map_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


class TestRecallAtK:
    def test_perfect_recall(self):
        assert recall_at_k([1, 2, 3], {1, 2, 3}, k=3) == 1.0

    def test_partial_recall(self):
        assert recall_at_k([1, 2, 3], {1, 2, 3, 4}, k=3) == 0.75

    def test_no_recall(self):
        assert recall_at_k([4, 5, 6], {1, 2, 3}, k=3) == 0.0

    def test_empty_relevant(self):
        assert recall_at_k([1, 2, 3], set(), k=3) == 0.0

    def test_k_larger_than_list(self):
        assert recall_at_k([1, 2], {1, 2, 3}, k=5) == pytest.approx(2 / 3)


class TestPrecisionAtK:
    def test_perfect_precision(self):
        assert precision_at_k([1, 2, 3], {1, 2, 3}, k=3) == 1.0

    def test_half_precision(self):
        assert precision_at_k([1, 4, 2, 5], {1, 2}, k=4) == 0.5

    def test_no_precision(self):
        assert precision_at_k([4, 5, 6], {1, 2, 3}, k=3) == 0.0

    def test_k_zero(self):
        assert precision_at_k([1, 2], {1}, k=0) == 0.0


class TestHitRateAtK:
    def test_hit(self):
        assert hit_rate_at_k([1, 2, 3], {2}, k=3) == 1.0

    def test_miss(self):
        assert hit_rate_at_k([1, 2, 3], {5}, k=3) == 0.0


class TestNDCGAtK:
    def test_perfect_ranking(self):
        result = ndcg_at_k([1, 2, 3], {1, 2, 3}, k=3)
        assert result == pytest.approx(1.0)

    def test_worst_ranking(self):
        result = ndcg_at_k([4, 5, 1], {1}, k=3)
        # Relevant item at position 3 instead of 1
        assert result < 1.0
        assert result > 0.0

    def test_empty_relevant(self):
        assert ndcg_at_k([1, 2, 3], set(), k=3) == 0.0


class TestAveragePrecisionAtK:
    def test_all_relevant_at_top(self):
        result = average_precision_at_k([1, 2, 3, 4, 5], {1, 2, 3}, k=5)
        # P(1)=1/1, P(2)=2/2, P(3)=3/3, AP = (1+1+1)/3 = 1.0
        assert result == pytest.approx(1.0)

    def test_some_relevant(self):
        result = average_precision_at_k([1, 4, 2, 5, 3], {1, 2, 3}, k=5)
        # P(1)=1/1=1, P(3)=2/3, P(5)=3/5; AP = (1+2/3+3/5)/3
        assert result == pytest.approx((1.0 + 2 / 3 + 3 / 5) / 3)

    def test_no_relevant(self):
        assert average_precision_at_k([4, 5, 6], {1, 2}, k=3) == 0.0


class TestMAPAtK:
    def test_two_users(self):
        recs = [[1, 2, 3], [4, 5, 6]]
        rels = [{1, 2, 3}, {4, 5, 6}]
        assert map_at_k(recs, rels, k=3) == pytest.approx(1.0)

    def test_empty(self):
        assert map_at_k([], [], k=5) == 0.0


class TestComputeAllMetrics:
    def test_returns_all_metrics(self):
        result = compute_all_metrics([1, 2, 3, 4, 5], {1, 3}, k_values=[3, 5])
        assert "recall@3" in result
        assert "precision@5" in result
        assert "ndcg@3" in result
        assert "hit_rate@5" in result
        assert "ap@3" in result


class TestAggregateMetrics:
    def test_averages(self):
        metrics = [
            {"recall@10": 0.5, "ndcg@10": 0.4},
            {"recall@10": 0.7, "ndcg@10": 0.6},
        ]
        result = aggregate_metrics(metrics)
        assert result["recall@10"] == pytest.approx(0.6)
        assert result["ndcg@10"] == pytest.approx(0.5)

    def test_empty(self):
        assert aggregate_metrics([]) == {}
