import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

import numpy as np

from app.retrieval.dense import dense_search
from app.retrieval.bm25 import bm25_search
from app.retrieval.hybrid import hybrid_search
from evaluation.metrics import retrieval_metrics


ROOT = Path(__file__).resolve().parents[1]

DATASET_FILE = ROOT / "evaluation/dataset.json"
RESULTS_DIR = ROOT / "evaluation/results"

TOP_K = 5

RETRIEVERS = {
    "bm25": bm25_search,
    "dense": dense_search,
    "hybrid": hybrid_search
}


def run_benchmark():

    dataset = json.loads(
        DATASET_FILE.read_text(encoding="utf-8")
    )

    print(f"Loaded {len(dataset)} evaluation questions")

    # Warm up each retrieval strategy before timing
    print("Warming up retrieval engines...")

    for retriever in RETRIEVERS.values():
        retriever("PyTorch tensor operations", top_k=TOP_K)

    details = []

    strategies = list(RETRIEVERS)

    for index, item in enumerate(dataset):

        print(
            f"[{index + 1}/{len(dataset)}] "
            f"{item['question']}"
        )

        # Rotate execution order to reduce ordering bias
        offset = index % len(strategies)

        execution_order = (
            strategies[offset:] + strategies[:offset]
        )

        for strategy in execution_order:

            retriever = RETRIEVERS[strategy]

            start = time.perf_counter()

            results = retriever(
                item["question"],
                top_k=TOP_K
            )

            latency_ms = (
                time.perf_counter() - start
            ) * 1000

            metrics = retrieval_metrics(
                results,
                item["relevant_source_urls"],
                k=TOP_K
            )

            details.append({
                "question_id": item["id"],
                "question": item["question"],
                "category": item["category"],
                "answerable": item["answerable"],
                "strategy": strategy,
                "latency_ms": round(latency_ms, 3),
                **metrics,
                "retrieved": [
                    {
                        "chunk_id": result["chunk_id"],
                        "title": result["title"],
                        "source_url": result["source_url"],
                        "rank": result["rank"],
                        "score": float(result["score"])
                    }
                    for result in results
                ]
            })

    summary = {}

    for strategy in RETRIEVERS:

        rows = [
            row for row in details
            if row["strategy"] == strategy
        ]

        answerable_rows = [
            row for row in rows
            if row["answerable"]
        ]

        latencies = [
            row["latency_ms"] for row in rows
        ]

        summary[strategy] = {
            "evaluated_queries": len(rows),
            "answerable_queries": len(answerable_rows),

            "source_recall_at_5": round(
                mean(
                    row["recall_at_k"]
                    for row in answerable_rows
                ), 4
            ),

            "source_mrr_at_5": round(
                mean(
                    row["mrr_at_k"]
                    for row in answerable_rows
                ), 4
            ),

            "source_hit_at_5": round(
                mean(
                    row["hit_at_k"]
                    for row in answerable_rows
                ), 4
            ),

            "p50_latency_ms": round(
                median(latencies), 2
            ),

            "p95_latency_ms": round(
                float(np.percentile(latencies, 95)), 2
            )
        }

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": hashlib.sha256(
            DATASET_FILE.read_bytes()
        ).hexdigest(),
        "top_k": TOP_K,
        "metrics": summary
    }

    (RESULTS_DIR / "retrieval_summary.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    (RESULTS_DIR / "retrieval_details.json").write_text(
        json.dumps(details, indent=2),
        encoding="utf-8"
    )

    print("\n--- Retrieval Benchmark Summary ---")

    for strategy, metrics in summary.items():

        print(f"\n{strategy.upper()}")

        for name, value in metrics.items():
            print(f"{name}: {value}")

    print(f"\nResults saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    run_benchmark()