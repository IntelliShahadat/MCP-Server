from llm_client import get_llm_client
from rag.ingest import get_collection


def search_hr_policies(query: str, top_k: int = 4) -> list[dict]:
    """
    Embeds the user's question and does a similarity search against the
    ingested HR policy chunks. Returns the raw chunks + source filenames so
    the LLM can ground its answer in them (and so we can show citations).
    """
    llm = get_llm_client()
    query_embedding = llm.embed(query)

    collection = get_collection()
    results = collection.query(query_embeddings=[query_embedding], n_results=top_k)

    hits = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    for doc, meta in zip(docs, metas):
        hits.append({"text": doc, "source": meta.get("source", "unknown")})
    return hits
