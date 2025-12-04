import logging

from relic_qa.vector_db.chroma import ChromaCollection

from ..base_types import EmbedFn, Query

logger = logging.getLogger(__name__)


class Retriever:
    def __init__(self, embed_fn: EmbedFn, num_results: int = 10) -> None:
        self.embed = embed_fn
        self.num_results = num_results

    async def retrieve(self, query: Query, collection: ChromaCollection) -> list[str]:
        embeddings = await self.embed([query])
        result = await collection.query(embeddings, n_results=self.num_results)
        docs = result.documents
        if docs is None:
            # error of chroma
            raise RuntimeError("documents not in chroma query results")

        return docs[0]
