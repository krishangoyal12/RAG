"""Embedding module for initializing the embedding model and generating embeddings."""

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


def get_embedding_model(
    model_name: str,
    progress_bar: bool = True,
) -> HuggingFaceEmbeddings:
    """Initialize a HuggingFace embedding model with optional progress bar."""
    return HuggingFaceEmbeddings(
        model_name=model_name,
        show_progress=progress_bar,
    )


def embed_chunks(
    chunks: list[Document],
    embeddings: HuggingFaceEmbeddings,
) -> list[list[float]]:
    """Generate and log embeddings for a list of document chunks."""
    texts = [chunk.page_content for chunk in chunks]
    vectors = embeddings.embed_documents(texts)

    print(f"\nGenerated {len(vectors)} embeddings (dim={len(vectors[0]) if vectors else 0}):")
    for i, vec in enumerate(vectors, start=1):
        print(f"  [Embedding {i}] first 5 dims: {vec[:5]}")

    return vectors

