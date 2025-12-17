import logging
from typing import Any

from langchain_core.tools import BaseTool, tool
from langchain.tools import ToolRuntime
from langchain.agents import AgentState
from pydantic import BaseModel, Field

from ...types import AgentContext, ResponseSchema
from ...configs import AgentConfig
from ...embedder import SelfImplemented
from .rag import Rag

logger = logging.getLogger(__name__)


description = """Fetch semantically similar text snippets from the vector database based on the query."""


class RagInput(BaseModel):
    """Input for rag."""

    query: str = Field(
        description="Natural-language query used to fetch similar snippets."
    )


def get_rag_tool(config: AgentConfig, num_results=10) -> BaseTool:

    embedder = SelfImplemented(config.embedder)
    rag_instance = Rag[Any](config.vector_db_url, embedder, num_results=num_results)

    @tool(description=description, args_schema=RagInput)
    async def rag(
        query: str,
        runtime: ToolRuntime[AgentContext, AgentState[ResponseSchema]],
    ) -> list[str]:

        logger.debug(f"{query=}")

        query_result = await rag_instance(
            query, tenant=runtime.context.tenant, database=runtime.context.database
        )
        doc_lists = query_result.documents
        if doc_lists is None:
            # error of chroma
            raise RuntimeError("documents not in chroma query results")

        logger.debug(f"{doc_lists=}")

        docs = doc_lists[0]
        if len(docs) == 0:
            docs.append("No information fetched from db for current query.")

        return [doc for doc in docs if doc is not None]

    return rag
