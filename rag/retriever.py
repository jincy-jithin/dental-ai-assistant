from pathlib import Path
import streamlit as st

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from rag.ingest import create_vector_db

BASE_DIR = Path(__file__).parent.parent
chroma_db_path = BASE_DIR / "vectorstore"

# -------------------------
# Load or Create DB
# -------------------------


@st.cache_resource
def get_vector_db():

    embeddings = HuggingFaceEmbeddings(
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
    )

    if chroma_db_path.exists():
        return Chroma(
            persist_directory = str(chroma_db_path),
            embedding_function=embeddings
        )
    else:
        return create_vector_db()
    
# -------------------------
# Retriever
# -------------------------

@st.cache_resource
def get_retriever():

    db = get_vector_db()
    return db.as_retriever(
        search_type="mmr",
        search_kwargs={"k":5, "fetch_k":20}
    )

def search_docs(query:str):
    retriever = get_retriever()
    docs = retriever.invoke(query)

    return "\n\n".join([doc.page_content for doc in docs])
