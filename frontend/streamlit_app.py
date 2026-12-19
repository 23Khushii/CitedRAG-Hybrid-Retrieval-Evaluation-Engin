"""CitedRAG's document Q&A and evaluation dashboard."""

import os
import re
from urllib.parse import urlparse

import pandas as pd
import requests
import streamlit as st


API_URL = os.getenv("CITEDRAG_API_URL", "http://127.0.0.1:8000").rstrip("/")

STRATEGIES = {
    "Hybrid": "hybrid",
    "Dense": "dense",
    "BM25": "bm25",
}


st.set_page_config(
    page_title="CitedRAG",
    page_icon="📚",
    layout="wide",
)


def api_request(method, path, **kwargs):
    try:
        response = requests.request(
            method,
            API_URL + path,
            timeout=90,
            **kwargs,
        )
    except requests.ConnectionError as error:
        raise RuntimeError(
            "Cannot reach CitedRAG's API. Start the FastAPI backend and retry."
        ) from error
    except requests.Timeout as error:
        raise RuntimeError("The request timed out. Please try again.") from error
    except requests.RequestException as error:
        raise RuntimeError("The API request could not be completed.") from error

    if not response.ok:
        try:
            detail = response.json().get("detail")
        except (ValueError, AttributeError):
            detail = None

        if response.status_code == 429:
            raise RuntimeError("The LLM rate limit was reached. Please retry shortly.")

        raise RuntimeError(
            detail if isinstance(detail, str)
            else f"The API returned HTTP {response.status_code}."
        )

    try:
        return response.json()
    except ValueError as error:
        raise RuntimeError("The backend returned an invalid JSON response.") from error


@st.cache_data(ttl=30, show_spinner=False)
def get_benchmarks():
    return api_request("GET", "/benchmarks")


def trusted_source_url(url):
    parsed = urlparse(url)
    return (
        parsed.scheme == "https"
        and parsed.netloc == "docs.pytorch.org"
        and parsed.path.startswith("/docs/2.9/")
    )


def linked_answer(result):
    links = {
        int(source["citation"]): source["url"]
        for source in result.get("sources", [])
        if trusted_source_url(source.get("url", ""))
    }

    def replace_citation(match):
        citation = int(match.group(1))
        if citation in links:
            return f"[{citation}]({links[citation]})"
        return match.group(0)

    return re.sub(r"\[(\d+)\]", replace_citation, result["answer"])


def render_answer(result):
    if result.get("abstained"):
        st.warning(result["answer"])
    else:
        st.markdown(linked_answer(result))

    strategy = result.get("strategy", "").upper()
    latency_ms = result.get("latency_ms")
    latency = f"{latency_ms / 1000:.2f}s" if latency_ms is not None else "—"
    st.caption(f"{strategy} retrieval · {latency} response time")

    sources = result.get("sources", [])

    if sources:
        with st.expander(f"Cited evidence ({len(sources)})", expanded=False):
            for source in sources:
                title = source.get("title", "Source")
                citation = source.get("citation")
                url = source.get("url", "")

                st.write(f"**[{citation}] {title}**")
                if trusted_source_url(url):
                    st.markdown(f"[Open PyTorch documentation]({url})")

                st.text(source.get("text", ""))
                st.divider()

    contexts = result.get("retrieved_contexts", [])

    if contexts:
        with st.expander("Inspect retrieval ranking"):
            rows = [
                {
                    "Rank": context.get("rank"),
                    "Document": context.get("title"),
                    "Score": round(float(context.get("score", 0)), 4),
                    "Dense rank": context.get("dense_rank"),
                    "BM25 rank": context.get("bm25_rank"),
                }
                for context in contexts
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            st.caption("Scores are strategy-specific and are not directly comparable.")


def render_benchmarks():
    st.subheader("Retrieval performance")

    try:
        data = get_benchmarks()
    except RuntimeError as error:
        st.error(str(error))
        return

    retrieval = data.get("retrieval") or {}
    metrics = retrieval.get("metrics", {})

    if metrics:
        recall_chart = []
        table_rows = []

        for strategy, values in metrics.items():
            label = strategy.upper()
            recall_chart.append({
                "Strategy": label,
                "Source recall@5 (%)": values["source_recall_at_5"] * 100,
                "Source MRR@5 (%)": values["source_mrr_at_5"] * 100,
            })

            table_rows.append({
                "Strategy": label,
                "Source recall@5": f'{values["source_recall_at_5"]:.1%}',
                "Source MRR@5": f'{values["source_mrr_at_5"]:.4f}',
                "Source hit@5": f'{values["source_hit_at_5"]:.1%}',
                "p50 latency (ms)": values["p50_latency_ms"],
                "p95 latency (ms)": values["p95_latency_ms"],
            })

        hybrid = metrics.get("hybrid")
        dense = metrics.get("dense")

        cards = st.columns(3)
        if hybrid:
            gain = (
                f'{(hybrid["source_recall_at_5"] - dense["source_recall_at_5"]) * 100:+.1f} pp vs dense'
                if dense else None
            )
            cards[0].metric(
                "Hybrid source recall@5",
                f'{hybrid["source_recall_at_5"]:.1%}',
                delta=gain,
            )
            cards[1].metric("Hybrid p50 latency", f'{hybrid["p50_latency_ms"]:.1f} ms')

        n = next(iter(metrics.values()))
        cards[2].metric("Evaluated queries", n.get("evaluated_queries", "—"))

        st.bar_chart(
            pd.DataFrame(recall_chart).set_index("Strategy"),
            stack=False,
            y_label="Score (%)",
        )
        st.dataframe(pd.DataFrame(table_rows), hide_index=True)
        st.caption(
            f'Source metrics use {n.get("answerable_queries", "—")} answerable questions. '
            "These measure annotated source-page retrieval, not chunk-level recall. "
            "Latency includes answerable and unanswerable queries."
        )
    else:
        st.info("Retrieval benchmark results are not available.")

    st.divider()
    st.subheader("Answer quality")

    answer_eval = data.get("answer_evaluation")
    scope = data.get("evaluation_scope", "pending")

    if not answer_eval:
        st.info("Answer evaluation is pending.")
        return

    if scope == "pilot":
        st.warning(
            "Pilot evaluation only. The sample is small, and judge settings "
            "changed during pilot development. These results are not a definitive comparison."
        )
    else:
        st.caption("Full answer evaluation results returned by the API.")

    def fmt(value):
        return f"{value:.4f}" if isinstance(value, (float, int)) else "—"

    quality_rows = []

    for strategy, values in answer_eval.items():
        quality_rows.append({
            "Strategy": strategy.upper(),
            "Questions": values.get("evaluated_questions"),
            "Faithfulness": fmt(values.get("faithfulness")),
            "Faithfulness samples": values.get("faithfulness_sample_count"),
            "Factual correctness (F1)": fmt(values.get("factual_correctness")),
            "Abstention accuracy": fmt(values.get("abstention_accuracy")),
        })

    st.dataframe(pd.DataFrame(quality_rows), hide_index=True)
    st.caption(
        "Faithfulness excludes abstained answers; factual correctness assigns zero "
        "to abstention on answerable questions."
    )


if "messages" not in st.session_state:
    st.session_state.messages = []


st.title("CitedRAG")
st.caption("Citation-backed answers from the PyTorch 2.9 documentation")

with st.sidebar:
    st.header("Retrieval settings")

    strategy_label = st.radio(
        "Retrieval method",
        list(STRATEGIES),
        index=0,
        help="Hybrid combines semantic and keyword retrieval using RRF.",
    )

    top_k = st.slider(
        "Retrieved chunks",
        min_value=1,
        max_value=10,
        value=5,
    )

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("Questions are evaluated independently against the indexed corpus.")


chat_tab, benchmark_tab = st.tabs(["Document Q&A", "Evaluation dashboard"])

with chat_tab:
    if not st.session_state.messages:
        st.info(
            "Try: What is the difference between Adam and AdamW? "
            "Or: How do I check whether CUDA is available?"
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.text(message["content"])
            else:
                render_answer(message["result"])

    question = st.chat_input(
        "Ask a PyTorch question",
        max_chars=1000,
        key="question_input",
    )

    if question and question.strip():
        st.session_state.messages.append(
            {"role": "user", "content": question}
        )

        with st.chat_message("user"):
            st.text(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Retrieving evidence and generating an answer..."):
                    result = api_request(
                        "POST",
                        "/ask",
                        json={
                            "question": question,
                            "strategy": STRATEGIES[strategy_label],
                            "top_k": top_k,
                        },
                    )

                st.session_state.messages.append(
                    {"role": "assistant", "result": result}
                )
                render_answer(result)

            except RuntimeError as error:
                st.error(str(error))


with benchmark_tab:
    if st.button("Refresh benchmark data"):
        get_benchmarks.clear()

    render_benchmarks()
