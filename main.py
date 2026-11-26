"""Entrypoint for running the text ingestion pipeline."""

import os

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")

from chunking import chunk_text
from embedding import embed_chunks, get_embedding_model
from vector_store import create_vector_store

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
PROGRESS_BAR = True


def main() -> None:
    sample_text = """
    Retrieval-Augmented Generation (RAG) is a technique that enhances large language models
    by retrieving relevant external knowledge before generating a response. Instead of relying
    solely on the model's parametric memory, a RAG system searches a vector database for
    document chunks that are semantically similar to the user's query.

    The ingestion pipeline is the first stage of RAG. It typically involves loading raw text,
    splitting it into manageable chunks with some overlap to preserve context across boundaries,
    converting each chunk into a dense vector embedding, and storing those vectors in a
    vector store for fast similarity search.
    """.strip()

    # 1. Chunking
    chunks = chunk_text(
        text=sample_text,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    # 2. Embedding
    embeddings = get_embedding_model(
        model_name=MODEL_NAME,
        progress_bar=PROGRESS_BAR,
    )
    embed_chunks(chunks=chunks, embeddings=embeddings)

    # 3. Vector Store
    create_vector_store(documents=chunks, embeddings=embeddings)


if __name__ == "__main__":
    main()
