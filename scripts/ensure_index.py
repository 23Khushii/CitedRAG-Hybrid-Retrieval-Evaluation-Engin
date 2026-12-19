"""Create the local vector index only when the corpus/model changes."""

import hashlib
import json

from app.retrieval.dense import (
    CHUNKS_FILE,
    COLLECTION_NAME,
    MODEL_NAME,
    QDRANT_PATH,
    VECTOR_SIZE,
    build_index,
    get_client,
)


def main():
    raw = CHUNKS_FILE.read_bytes()
    chunks = json.loads(raw)

    if not chunks:
        raise RuntimeError("No chunks found. Run ingestion and chunking first.")

    QDRANT_PATH.mkdir(parents=True, exist_ok=True)

    manifest_path = QDRANT_PATH / ".citedrag-index.json"

    expected = {
        "chunks_sha256": hashlib.sha256(raw).hexdigest(),
        "model": MODEL_NAME,
        "dimension": VECTOR_SIZE,
        "count": len(chunks),
    }

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        manifest = None

    client = get_client()
    try:
        valid = (
            manifest == expected
            and client.collection_exists(COLLECTION_NAME)
            and client.count(
                collection_name=COLLECTION_NAME,
                exact=True,
            ).count == len(chunks)
        )
    finally:
        client.close()

    if valid:
        print(f"Reusing persistent index with {len(chunks)} vectors.", flush=True)
        return

    print(f"Preparing persistent index for {len(chunks)} chunks.", flush=True)
    build_index()

    # Mark the index as reusable only after successful indexing.
    manifest_path.write_text(
        json.dumps(expected, indent=2),
        encoding="utf-8",
    )

    print("Persistent index ready.", flush=True)


if __name__ == "__main__":
    main()
