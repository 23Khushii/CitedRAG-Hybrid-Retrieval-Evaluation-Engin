def retrieval_metrics(results, relevant_urls, k=5):

    gold = set(relevant_urls)

    if not gold:
        return {
            "recall_at_k": None,
            "mrr_at_k": None,
            "hit_at_k": None
        }

    retrieved = [
        result["source_url"]
        for result in results[:k]
    ]

    matched = set(retrieved) & gold

    recall = len(matched) / len(gold)

    reciprocal_rank = 0.0

    for rank, url in enumerate(retrieved, start=1):

        if url in gold:
            reciprocal_rank = 1 / rank
            break

    return {
        "recall_at_k": recall,
        "mrr_at_k": reciprocal_rank,
        "hit_at_k": float(bool(matched))
    }