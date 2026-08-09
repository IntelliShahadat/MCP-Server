import os
import uuid
from pypdf import PdfReader
import chromadb
from dotenv import load_dotenv

from llm_client import get_llm_client

load_dotenv()

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_store")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "hr_policies")

_chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
_collection = _chroma_client.get_or_create_collection(name=CHROMA_COLLECTION)


def _chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Simple sliding-window chunking by characters. Good enough for policy PDFs;
    swap for a token-aware splitter (e.g. langchain's RecursiveCharacterTextSplitter)
    if you need finer control later."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return [c.strip() for c in chunks if c.strip()]


def extract_pdf_text(file_path: str) -> str:
    reader = PdfReader(file_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def ingest_pdf(file_path: str, original_name: str, doc_label: str) -> dict:
    """
    Reads a PDF, chunks it, embeds each chunk (via Ollama's embedding model),
    and stores it in ChromaDB with metadata pointing back to the source file.
    Returns the list of vector ids created, so they can be deleted later.
    """
    llm = get_llm_client()
    text = extract_pdf_text(file_path)
    chunks = _chunk_text(text)

    if not chunks:
        raise ValueError("No extractable text found in PDF (is it a scanned image?)")

    ids, embeddings, documents, metadatas = [], [], [], []
    for i, chunk in enumerate(chunks):
        chunk_id = f"{doc_label}-{uuid.uuid4().hex[:8]}-{i}"
        embeddings.append(llm.embed(chunk))
        ids.append(chunk_id)
        documents.append(chunk)
        metadatas.append({"source": original_name, "doc_label": doc_label, "chunk_index": i})

    _collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)

    return {"vector_ids": ids, "chunk_count": len(chunks)}


def delete_document_vectors(vector_ids: list[str]):
    if vector_ids:
        _collection.delete(ids=vector_ids)


def get_collection():
    return _collection
