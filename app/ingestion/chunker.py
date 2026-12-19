import json
import uuid
from pathlib import Path

from transformers import AutoTokenizer


MODEL_NAME = "BAAI/bge-small-en-v1.5"

CHUNK_SIZE = 384
CHUNK_OVERLAP = 64

ROOT_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT_DIR / "data/raw/documents.json"
OUTPUT_FILE = ROOT_DIR / "data/processed/chunks.json"


def chunk_document(document, tokenizer):

    text = document["text"]

    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        verbose=False
    )

    offsets = encoded["offset_mapping"]
    total_tokens = len(offsets)

    chunks = []
    start = 0

    while start < total_tokens:

        end = min(start + CHUNK_SIZE, total_tokens)

        start_char = offsets[start][0]
        end_char = offsets[end - 1][1]

        chunk_text = text[start_char:end_char]

        chunk_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"{document['document_id']}:{start_char}:{end_char}"
            )
        )

        embedding_text = (
            f"{document['title']}\n\n{chunk_text}"
        )

        embedding_token_count = len(
            tokenizer.encode(
                embedding_text,
                add_special_tokens=True,
                verbose=False
            )
        )

        if embedding_token_count > 512:
            raise ValueError(
                f"Chunk exceeds model token limit: {chunk_id}"
            )

        chunks.append({
            "chunk_id": chunk_id,
            "document_id": document["document_id"],
            "title": document["title"],
            "source_url": document["source_url"],
            "version": document["version"],
            "chunk_index": len(chunks),
            "start_char": start_char,
            "end_char": end_char,
            "token_count": end - start,
            "embedding_token_count": embedding_token_count,
            "text": chunk_text
        })

        if end == total_tokens:
            break

        start = end - CHUNK_OVERLAP

    return chunks


def process_documents():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=True
    )

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        documents = json.load(file)

    all_chunks = []

    for document in documents:

        chunks = chunk_document(document, tokenizer)
        all_chunks.extend(chunks)

        print(
            f"{document['title']}: {len(chunks)} chunks"
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            all_chunks,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\n--- Chunking Summary ---")
    print(f"Documents processed: {len(documents)}")
    print(f"Total chunks: {len(all_chunks)}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    process_documents()