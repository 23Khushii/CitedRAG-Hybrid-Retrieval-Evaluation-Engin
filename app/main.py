import json
import logging

from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from groq import RateLimitError

from app.generation.answer import answer_question


ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "evaluation/results"

logger = logging.getLogger(__name__)

# Protect Qdrant's local persistent storage from
# concurrent requests opening it simultaneously.
query_lock = Lock()


app = FastAPI(
    title="CitedRAG API",
    description=(
        "Hybrid retrieval and citation-backed "
        "Q&A over PyTorch documentation."
    ),
    version="1.0.0"
)


class AskRequest(BaseModel):

    question: str = Field(
        min_length=3,
        max_length=1000
    )

    strategy: Literal[
        "dense",
        "bm25",
        "hybrid"
    ] = "hybrid"

    top_k: int = Field(
        default=5,
        ge=1,
        le=10
    )


@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "service": "CitedRAG",
        "version": "1.0.0"
    }


@app.post("/ask")
def ask(request: AskRequest):

    question = request.question.strip()

    if len(question) < 3:

        raise HTTPException(
            status_code=422,
            detail="Please enter a valid question."
        )

    try:

        with query_lock:

            result = answer_question(
                question=question,
                strategy=request.strategy,
                top_k=request.top_k
            )

        return result

    except RateLimitError:

        raise HTTPException(
            status_code=429,
            detail=(
                "The LLM rate limit has been reached. "
                "Please try again shortly."
            )
        )

    except Exception as error:

        logger.error(
            "Answer generation failed: %s",
            type(error).__name__
        )

        raise HTTPException(
            status_code=500,
            detail="Answer generation failed."
        )


def read_json_if_exists(path):

    if not path.exists():
        return None

    return json.loads(
        path.read_text(encoding="utf-8")
    )


@app.get("/benchmarks")
def get_benchmarks():

    retrieval = read_json_if_exists(
        RESULTS_DIR / "retrieval_summary.json"
    )

    full_answer_eval = read_json_if_exists(
        RESULTS_DIR / "answer_summary.json"
    )

    pilot_answer_eval = read_json_if_exists(
        RESULTS_DIR / "answer_pilot_summary.json"
    )

    return {
        "retrieval": retrieval,
        "answer_evaluation": (
            full_answer_eval or pilot_answer_eval
        ),
        "evaluation_scope": (
            "full" if full_answer_eval else
            "pilot" if pilot_answer_eval else
            "pending"
        )
    }