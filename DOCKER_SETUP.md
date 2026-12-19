# CitedRAG — local Docker deployment

Extract these files into the existing CitedRAG repository root, maintaining the scripts/ directory.

Prerequisites: the previously created app/ and frontend/ modules, data/processed/chunks.json, evaluation/results/retrieval_summary.json, and a local .env file containing GROQ_API_KEY. Docker Desktop must be running in Linux-container mode.

1. Stop the existing native FastAPI and Streamlit processes with Ctrl+C in their respective terminals.
2. From the repository root run `docker compose config --quiet`.
3. Run `docker compose up --build`.
4. Wait for the initial CPU embedding index to build and the API health check to pass.
5. Open http://localhost:8501 and http://localhost:8000/docs.

The API mounts local corpus data, evaluation results, and the existing .env read-only. The .env file is excluded from the build context and is not copied into either image. Docker volumes persist the Qdrant index and Hugging Face model cache; they are independent from the native Windows Qdrant directory.

The frontend talks to the API using the Compose service hostname (http://api:8000).

To stop: `docker compose down`. Do not use `-v` unless you intentionally want to delete the container's persistent index and model cache.

This is a local, single-instance deployment, not a public hosted demo. Keep the API key private and add public usage/rate controls before exposing it externally.
