"""Streamlit UI for the LangChain text ingestion pipeline."""

import os

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")

import streamlit as st

from chunking import chunk_text
from embedding import embed_chunks, get_embedding_model
from vector_store import create_vector_store

st.set_page_config(page_title="LangChain Ingestion Pipeline", layout="wide")
st.title("LangChain Text Ingestion Pipeline")

model_name = st.sidebar.text_input(
    "Embedding Model",
    value="sentence-transformers/all-MiniLM-L6-v2",
)
chunk_size = st.sidebar.slider("Chunk Size", min_value=50, max_value=1000, value=300, step=50)
chunk_overlap = st.sidebar.slider("Chunk Overlap", min_value=0, max_value=200, value=50, step=10)

default_text = (
    "Retrieval-Augmented Generation (RAG) is a technique that enhances large language models "
    "by retrieving relevant external knowledge before generating a response. Instead of relying "
    "solely on the model's parametric memory, a RAG system searches a vector database for "
    "document chunks that are semantically similar to the user's query.\n\n"
    "The ingestion pipeline is the first stage of RAG. It typically involves loading raw text, "
    "splitting it into manageable chunks with some overlap to preserve context across boundaries, "
    "converting each chunk into a dense vector embedding, and storing those vectors in a "
    "vector store for fast similarity search."
)

text_input = st.text_area("Input Text", value=default_text, height=200)

if st.button("Run Ingestion", type="primary"):
    if not text_input.strip():
        st.warning("Please enter some text to ingest.")
    else:
        with st.spinner("Chunking text..."):
            chunks = chunk_text(
                text=text_input,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        st.subheader(f"Chunks ({len(chunks)})")
        for i, chunk in enumerate(chunks, start=1):
            with st.expander(f"Chunk {i} ({len(chunk.page_content)} chars)"):
                st.write(chunk.page_content)

        with st.spinner(f"Loading model '{model_name}' and generating embeddings..."):
            embeddings = get_embedding_model(model_name=model_name, progress_bar=False)
            vectors = embed_chunks(chunks=chunks, embeddings=embeddings)

        st.subheader(f"Embeddings ({len(vectors)} vectors, dim={len(vectors[0]) if vectors else 0})")
        for i, vec in enumerate(vectors, start=1):
            st.write(f"**Embedding {i}** (first 5 dims): `{vec[:5]}`")

        with st.spinner("Storing in InMemoryVectorStore..."):
            create_vector_store(documents=chunks, embeddings=embeddings)
        st.success("Chunks embedded and stored in InMemoryVectorStore!")

