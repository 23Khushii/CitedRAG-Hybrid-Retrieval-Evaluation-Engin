import argparse
import json
from functools import lru_cache
from pathlib import Path

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer


MODEL_NAME = "BAAI/bge-small-en-v1.5"
VECTOR_SIZE = 384
COLLECTION_NAME = "pytorch_docs"

QUERY_PREFIX = (
    "Represent this sentence for searching relevant passages: "
)

ROOT_DIR = Path(__file__).resolve().parents[2]

CHUNKS_FILE = ROOT_DIR / "data/processed/chunks.json"
QDRANT_PATH = ROOT_DIR / "qdrant_storage"


@lru_cache(maxsize=1)
def get_model():
    return SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )


def get_client():
    return QdrantClient(path=str(QDRANT_PATH))


def build_index():

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    print(f"Loaded {len(chunks)} chunks")

    model = get_model()

    texts = [
        f"{chunk['title']}\n\n{chunk['text']}"
        for chunk in chunks
    ]

    print("Generating embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    print(f"Embedding shape: {embeddings.shape}")

    if embeddings.shape != (len(chunks), VECTOR_SIZE):
        raise ValueError("Unexpected embedding dimensions")

    client = get_client()

    try:
        # Rebuild the dedicated generated collection
        if client.collection_exists(COLLECTION_NAME):
            client.delete_collection(COLLECTION_NAME)

        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE
            )
        )

        points = [
            models.PointStruct(
                id=chunk["chunk_id"],
                vector=embedding.tolist(),
                payload=chunk
            )
            for chunk, embedding in zip(chunks, embeddings)
        ]

        for start in range(0, len(points), 64):

            client.upsert(
                collection_name=COLLECTION_NAME,
                points=points[start:start + 64],
                wait=True
            )

        count = client.count(
            collection_name=COLLECTION_NAME,
            exact=True
        ).count

        print("\n--- Indexing Summary ---")
        print(f"Collection: {COLLECTION_NAME}")
        print(f"Indexed vectors: {count}")
        print(f"Vector dimension: {VECTOR_SIZE}")

        if count != len(chunks):
            raise ValueError("Index count verification failed")

    finally:
        client.close()


def dense_search(query, top_k=5):

    model = get_model()

    query_vector = model.encode(
        QUERY_PREFIX + query,
        normalize_embeddings=True
    ).tolist()

    client = get_client()

    try:
        response = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=top_k,
            with_payload=True
        )

        results = []

        for rank, point in enumerate(response.points, start=1):

            results.append({
                **point.payload,
                "score": point.score,
                "rank": rank
            })

        return results

    finally:
        client.close()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "action",
        choices=["index", "search"]
    )

    parser.add_argument("--query", type=str)
    parser.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args()

    if args.action == "index":
        build_index()

    elif args.action == "search":

        if not args.query:
            parser.error("--query is required for search")

        results = dense_search(
            args.query,
            args.top_k
        )

        for result in results:
            print("\n" + "-" * 60)
            print(f"Rank: {result['rank']}")
            print(f"Title: {result['title']}")
            print(f"Score: {result['score']:.4f}")
            print(f"Source: {result['source_url']}")
            print(result["text"][:350])