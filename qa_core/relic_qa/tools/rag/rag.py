import logging
from typing import Protocol, Sequence

from langchain_core.tools import BaseTool, tool
from langchain.tools import ToolRuntime
from langchain.agents import AgentState
from pydantic import BaseModel, Field

from relic_qa.types import AgentContext, Embedder, ResponseSchema
from relic_qa.vector_db.chroma import ChromaHttp, ChromaCollections, QueryResult

from .retriever import Retriever
from .file._index import EmbeddingMetadata

logger = logging.getLogger(__name__)


description = """Fetch semantically similar text snippets from the vector database based on the query."""


class ChunkAggregator(Protocol):

    def __call__(self, metadatas: Sequence[EmbeddingMetadata]) -> Sequence[str]: ...


class Rag:

    def __init__(
        self, embedder: Embedder, chunk_aggregator: ChunkAggregator, num_results=10
    ):
        self.retriever = Retriever[EmbeddingMetadata](embedder, num_results=num_results)
        self.chunk_aggregator = chunk_aggregator

    async def rag(
        self,
        query: str,
        collections: ChromaCollections,
    ) -> Sequence[str]:

        query_result = await self.retriever.retrieve([query], collections)
        chunks = self._get_chunks(query_result)
        if len(chunks) == 0:
            return ["No information fetched from db for current query."]

        return chunks

    def _get_chunks(
        self, query_result: QueryResult[EmbeddingMetadata]
    ) -> Sequence[str]:
        metadatas = query_result.metadatas  ############## TODO: 把確切的 chunk 放進去
        if metadatas is None:
            # error of chroma
            raise RuntimeError("documents not in chroma query results")

        logger.debug(f"{metadatas=}")

        return self.chunk_aggregator(metadatas[0])


class RagInput(BaseModel):
    """Input for rag."""

    query: str = Field(
        description="Natural-language query used to fetch similar snippets."
    )


def _get_rag_tool(rag_instance: Rag, chroma: ChromaHttp) -> BaseTool:

    @tool(description=description, args_schema=RagInput)
    async def rag(
        query: str,
        runtime: ToolRuntime[AgentContext, AgentState[ResponseSchema]],
    ) -> Sequence[str]:

        logger.debug(f"{query=}")
        collections = ChromaCollections(
            chroma, tenant=runtime.context.tenant, database=runtime.context.database
        )
        query_result = await rag_instance.rag(query, collections)
        return query_result

    return rag


def get_rag_tool(
    embedder: Embedder,
    chunk_aggregator: ChunkAggregator,
    chroma: ChromaHttp,
    num_results=10,
) -> BaseTool:

    rag_instance = Rag(embedder, chunk_aggregator, num_results=num_results)
    return _get_rag_tool(rag_instance, chroma)
