"""Chunking module for splitting raw text into LangChain Documents."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_text(
    text: str,
    chunk_size: int = 300,
    chunk_overlap: int = 50,
    source: str = "inline_text",
) -> list[Document]:
    """Split a block of text into overlapping LangChain Documents."""
    docs = [Document(page_content=text, metadata={"source": source})]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(docs)

    print(f"Created {len(chunks)} chunks:")
    for i, chunk in enumerate(chunks, start=1):
        print(f"  [Chunk {i}] ({len(chunk.page_content)} chars): {chunk.page_content!r}")

    return chunks

