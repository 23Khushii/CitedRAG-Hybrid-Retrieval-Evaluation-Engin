import json
import re
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi


ROOT_DIR = Path(__file__).resolve().parents[2]
CHUNKS_FILE = ROOT_DIR / "data/processed/chunks.json"


def tokenize(text):

    words = re.findall(
        r"[a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)*|\d+(?:\.\d+)?",
        text.lower()
    )

    tokens = []

    for word in words:

        # Preserve technical identifiers and their components
        expanded = [word] + re.split(r"[._]", word)

        tokens.extend(
            token for token in dict.fromkeys(expanded)
            if token
        )

    return tokens


@lru_cache(maxsize=1)
def load_index():

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    corpus = [
        tokenize(f"{chunk['title']}\n{chunk['text']}")
        for chunk in chunks
    ]

    bm25 = BM25Okapi(corpus)

    return bm25, chunks


def bm25_search(query, top_k=5):

    bm25, chunks = load_index()

    query_tokens = list(dict.fromkeys(tokenize(query)))

    if not query_tokens:
        return []

    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    results = []

    for index in ranked_indices:

        if scores[index] <= 0:
            continue

        results.append({
            **chunks[index],
            "score": float(scores[index]),
            "rank": len(results) + 1
        })

        if len(results) >= top_k:
            break

    return results