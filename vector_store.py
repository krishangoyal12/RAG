"""Vector store module for storing embedded documents."""

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore


def create_vector_store(
    documents: list[Document],
    embeddings: Embeddings,
) -> InMemoryVectorStore:
    """Create an InMemoryVectorStore from documents and an embedding model."""
    store = InMemoryVectorStore.from_documents(
        documents=documents,
        embedding=embeddings,
    )
    print("\nChunks embedded and stored in InMemoryVectorStore.")
    return store

