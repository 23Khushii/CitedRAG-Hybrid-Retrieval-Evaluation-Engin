import argparse

from app.retrieval.dense import dense_search
from app.retrieval.bm25 import bm25_search


def reciprocal_rank_fusion(
    dense_results,
    bm25_results,
    rank_constant=60,
    top_k=5
):

    fused = {}

    for strategy, results in [
        ("dense", dense_results),
        ("bm25", bm25_results)
    ]:

        for rank, result in enumerate(results, start=1):

            chunk_id = result["chunk_id"]

            if chunk_id not in fused:

                fused[chunk_id] = {
                    **result,
                    "rrf_score": 0.0,
                    "dense_rank": None,
                    "bm25_rank": None,
                    "dense_score": None,
                    "bm25_score": None
                }

            fused[chunk_id]["rrf_score"] += (
                1 / (rank_constant + rank)
            )

            fused[chunk_id][f"{strategy}_rank"] = rank

            fused[chunk_id][f"{strategy}_score"] = (
                result["score"]
            )

    ranked = sorted(
        fused.values(),
        key=lambda item: (
            -item["rrf_score"],
            item["chunk_id"]
        )
    )[:top_k]

    for rank, result in enumerate(ranked, start=1):
        result["rank"] = rank
        result["score"] = result["rrf_score"]

    return ranked


def hybrid_search(query, top_k=5, candidate_k=20):

    candidate_k = max(candidate_k, top_k)

    dense_results = dense_search(
        query,
        top_k=candidate_k
    )

    bm25_results = bm25_search(
        query,
        top_k=candidate_k
    )

    return reciprocal_rank_fusion(
        dense_results,
        bm25_results,
        top_k=top_k
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--query", required=True)

    parser.add_argument(
        "--strategy",
        choices=["dense", "bm25", "hybrid"],
        default="hybrid"
    )

    parser.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args()

    retrievers = {
        "dense": dense_search,
        "bm25": bm25_search,
        "hybrid": hybrid_search
    }

    results = retrievers[args.strategy](
        args.query,
        top_k=args.top_k
    )

    for result in results:

        print("\n" + "-" * 60)
        print(f"Rank: {result['rank']}")
        print(f"Title: {result['title']}")
        print(f"Score: {result['score']:.4f}")
        print(f"Source: {result['source_url']}")

        if args.strategy == "hybrid":
            print(f"Dense rank: {result['dense_rank']}")
            print(f"BM25 rank: {result['bm25_rank']}")

        print(result["text"][:250])