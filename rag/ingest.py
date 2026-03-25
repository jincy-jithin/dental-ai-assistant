from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

BASE_DIR = Path(__file__).parent.parent
document_path  = BASE_DIR / "data/clinic_docs.txt"
chroma_db_path = BASE_DIR / "vectorstore"


# -------------------------
# Load or Create Vector DB or create if not available 
# -------------------------

def create_vector_db():

    # Ensure the source document exists
    if not document_path.exists():
       raise FileNotFoundError(f"{document_path} not found")

    loader = TextLoader(document_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 800,
        chunk_overlap = 100
    )

    docs = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
    )

    db = Chroma.from_documents(
        docs,
        embedding = embeddings,
        persist_directory = str(chroma_db_path)

    )

    return db
if __name__ == "__main__":
    create_vector_db()
    print("Vector DB created")



     
