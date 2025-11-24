from typing import Any

import httpx

from .bases import EmbedFn


class ChromaHTTPClient:
    def __init__(self, base_url: str, collection: str, timeout: float = 10.0) -> None:
        self.base = base_url
        self.collection = collection
        self.timeout = timeout

    def add(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str] | None = None,
        metadatas: list[dict] | None = None,
    ) -> Any:
        """Add vectors to Chroma"""
        url = f"{self.base}/api/v1/collections/{self.collection}/add"

        payload = {
            "ids": ids,
            "embeddings": embeddings,
        }
        if documents:
            payload["documents"] = documents
        if metadatas:
            payload["metadatas"] = metadatas

        res = httpx.post(url, json=payload, timeout=self.timeout)
        res.raise_for_status()
        return res.json()

    def query(self, embedding, n_results: int = 5):
        url = f"{self.base}/api/v1/collections/{self.collection}/query"
        payload = {"query_embeddings": [embedding], "n_results": n_results}
        res = httpx.post(url, json=payload)
        return res.json()


class Retriever:
    def __init__(
        self, chroma_client: ChromaHTTPClient, embed_fn: EmbedFn, num_results: int = 5
    ) -> None:
        self.chroma = chroma_client
        self.embed = embed_fn
        self.num_results = num_results

    def __call__(self, query: str):
        vec = self.embed([query])[0]
        result = self.chroma.query(vec, n_results=self.num_results)

        docs = [
            {"page_content": doc, "metadata": {"id": _id}}
            for doc, _id in zip(result["documents"][0], result["ids"][0])
        ]
        return docs


def add_texts(
    texts: list[str],
    embed_fn: EmbedFn,
    chroma: ChromaHTTPClient,
):
    embed_vectors = embed_fn(texts)
    ids = [f"id-{i}" for i in range(len(texts))]
    return chroma.add(
        ids=ids,
        embeddings=embed_vectors,
        documents=texts,
        metadatas=[{} for _ in texts],
    )
