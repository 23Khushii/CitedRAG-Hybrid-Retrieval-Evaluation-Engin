import pytest

from evaluation.metrics import retrieval_metrics


def test_recall_and_mrr():

    results = [
        {"source_url": "C"},
        {"source_url": "A"},
        {"source_url": "D"},
        {"source_url": "B"},
        {"source_url": "A"}
    ]

    metrics = retrieval_metrics(
        results, ["A", "B"], k=5
    )

    assert metrics["recall_at_k"] == pytest.approx(1.0)
    assert metrics["mrr_at_k"] == pytest.approx(0.5)
    assert metrics["hit_at_k"] == 1.0


def test_no_relevant_results():

    metrics = retrieval_metrics(
        [{"source_url": "C"}], ["A"], k=5
    )

    assert metrics["recall_at_k"] == 0.0
    assert metrics["mrr_at_k"] == 0.0
    assert metrics["hit_at_k"] == 0.0


def test_unanswerable_question():

    metrics = retrieval_metrics(
        [{"source_url": "A"}], [], k=5
    )

    assert metrics["recall_at_k"] is None
    assert metrics["mrr_at_k"] is None
    assert metrics["hit_at_k"] is None