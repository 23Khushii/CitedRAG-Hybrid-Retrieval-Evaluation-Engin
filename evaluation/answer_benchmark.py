import argparse
import asyncio
import json
import math
import os
import re
import time
from pathlib import Path
from statistics import mean

from openai import AsyncOpenAI

from ragas.llms import llm_factory
from ragas.metrics.collections import (
    Faithfulness,
    FactualCorrectness,
)

from app.generation.answer import generate_answer, MODEL


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "evaluation/results"

JUDGE_MODEL = os.getenv(
    "GROQ_JUDGE_MODEL",
    "openai/gpt-oss-120b",
)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_checkpoint(results, path):
    # Use an atomic replacement to avoid a partially written checkpoint.
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary_path.replace(path)


async def score_with_retry(metric, **kwargs):
    max_attempts = 5

    for attempt in range(max_attempts):
        # Pace evaluation requests.
        await asyncio.sleep(8)

        try:
            return await metric.ascore(**kwargs)

        except Exception as error:
            message = str(error).lower()
            is_rate_limit = "429" in message or "rate limit" in message

            if not is_rate_limit or attempt == max_attempts - 1:
                raise

            wait_seconds = 20 * (2 ** attempt)
            print(
                f"Rate limit reached. "
                f"Retrying in {wait_seconds} seconds..."
            )
            await asyncio.sleep(wait_seconds)


async def run_evaluation(pilot=False):
    dataset = load_json(ROOT / "evaluation/dataset.json")
    chunks = load_json(ROOT / "data/processed/chunks.json")
    retrieval = load_json(RESULTS_DIR / "retrieval_details.json")

    questions = {item["id"]: item for item in dataset}
    chunk_map = {chunk["chunk_id"]: chunk for chunk in chunks}

    # Pilot: two answerable questions and one unanswerable question.
    if pilot:
        selected_ids = {"Q001", "Q032", "Q041"}
        retrieval = [
            row for row in retrieval
            if row["question_id"] in selected_ids
        ]

    checkpoint = RESULTS_DIR / (
        "answer_pilot.json" if pilot else "answer_details.json"
    )
    completed = load_json(checkpoint) if checkpoint.exists() else {}

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("Missing GROQ_API_KEY")

    client = AsyncOpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
    )

    judge = llm_factory(
    JUDGE_MODEL,
    client=client,
    max_tokens=4096,
    reasoning_effort="low"
)
    faithfulness = Faithfulness(llm=judge)
    correctness = FactualCorrectness(llm=judge, mode="f1")

    print(f"Generator: {MODEL}")
    print(f"Judge: {JUDGE_MODEL}")
    print(f"Evaluation cases: {len(retrieval)}")
    print(f"Existing checkpoint entries: {len(completed)}")

    try:
        for index, row in enumerate(retrieval, start=1):
            question_id = row["question_id"]
            strategy = row["strategy"]
            key = f"{question_id}:{strategy}"

            item = questions[question_id]
            contexts = [
                chunk_map[result["chunk_id"]]
                for result in row["retrieved"]
            ]

            print(f"\n[{index}/{len(retrieval)}] {question_id} - {strategy}")

            # Generate only if the answer has not already been saved.
            if key not in completed:
                start = time.perf_counter()
                generation = generate_answer(item["question"], contexts)
                latency = (time.perf_counter() - start) * 1000

                completed[key] = {
                    "question_id": question_id,
                    "strategy": strategy,
                    "question": item["question"],
                    "reference": item["reference_answer"],
                    "answerable": item["answerable"],
                    "answer": generation["answer"],
                    "abstained": generation["abstained"],
                    "generation_latency_ms": round(latency, 2),
                }
                save_checkpoint(completed, checkpoint)
                print("Answer generated and saved.")
            else:
                print("Using saved answer.")

            result = completed[key]

            result["abstention_correct"] = (
                result["abstained"] == (not item["answerable"])
            )

            if item["answerable"]:
                if result["abstained"]:
                    result["faithfulness"] = None
                    result["factual_correctness"] = 0.0
                    print("System incorrectly abstained on an answerable question.")
                else:
                    # Remove trailing citation labels for scoring.
                    answer = re.sub(
                        r"(?:\s*\[\d+\])+(?=\n|$)",
                        "",
                        result["answer"],
                    )

                    if "faithfulness" not in result:
                        print("Evaluating faithfulness...")

                        score = await score_with_retry(
                            faithfulness,
                            user_input=item["question"],
                            response=answer,
                            retrieved_contexts=[
                                f"{c['title']}\n{c['text']}"
                                for c in contexts
                            ],
                        )

                        value = float(score.value)

                        if not math.isfinite(value):
                            raise ValueError("Invalid faithfulness score")

                        result["faithfulness"] = value
                        save_checkpoint(completed, checkpoint)
                        print(f"Faithfulness: {value:.4f}")

                    else:
                        print("Using saved faithfulness score.")

                    if "factual_correctness" not in result:
                        print("Evaluating factual correctness...")

                        score = await score_with_retry(
                            correctness,
                            response=answer,
                            reference=item["reference_answer"],
                        )

                        value = float(score.value)

                        if not math.isfinite(value):
                            raise ValueError("Invalid correctness score")

                        result["factual_correctness"] = value
                        save_checkpoint(completed, checkpoint)
                        print(f"Factual correctness: {value:.4f}")

                    else:
                        print("Using saved correctness score.")
            else:
                # Score unanswerable questions using abstention accuracy.
                result["faithfulness"] = None
                result["factual_correctness"] = None
                print(f"Abstained: {result['abstained']}")
                print(f"Abstention correct: {result['abstention_correct']}")

            save_checkpoint(completed, checkpoint)

        summary = {}

        for strategy in ["bm25", "dense", "hybrid"]:
            rows = [
                row for row in completed.values()
                if row["strategy"] == strategy
            ]

            faith_scores = [
                row["faithfulness"] for row in rows
                if row.get("faithfulness") is not None
            ]

            correctness_scores = [
                row["factual_correctness"] for row in rows
                if row.get("factual_correctness") is not None
            ]

            summary[strategy] = {
                "evaluated_questions": len(rows),
                "faithfulness": (
                    round(mean(faith_scores), 4)
                    if faith_scores else None
                ),
                "faithfulness_sample_count": len(faith_scores),
                "factual_correctness": (
                    round(mean(correctness_scores), 4)
                    if correctness_scores else None
                ),
                "abstention_accuracy": (
                    round(
                        mean(row["abstention_correct"] for row in rows),
                        4,
                    )
                    if rows else None
                ),
            }

        print("\n--- Answer Evaluation Summary ---")
        print(json.dumps(summary, indent=2))

        summary_path = RESULTS_DIR / (
            "answer_pilot_summary.json" if pilot else "answer_summary.json"
        )
        save_checkpoint(summary, summary_path)
        print(f"\nSummary saved to: {summary_path}")

    finally:
        await client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    asyncio.run(run_evaluation(pilot=args.pilot))
