import logging
from typing import Any, Sequence

from langchain_core.tools import BaseTool, tool
from langchain.tools import ToolRuntime
from langchain.agents import AgentState
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from relic_qa.types import ResponseSchema
from relic_qa.configs import AgentConfig
from relic_qa.embedder import SelfImplemented
from relic_qa.tools.rag import Rag

from app.domain.embedding import EmbeddingMetadata
from app.db.repos import TextSpanRepo

from .types import AgentContext

logger = logging.getLogger(__name__)


description = """Fetch semantically similar text snippets from the vector database based on the query."""


class RagInput(BaseModel):
    """Input for rag."""

    query: str = Field(
        description="Natural-language query used to fetch similar snippets."
    )


def _get_file_chunks(
    metadatas: Sequence[EmbeddingMetadata], db: Session
) -> Sequence[str]:
    id_index_pairs = [(m["partition_id"], m["text_span_idx"]) for m in metadatas]
    extracted_spans = TextSpanRepo(db).get_text_span_file_content(id_index_pairs)
    texts = [span.content[span.start : span.end] for span in extracted_spans]
    return texts


def get_rag_tool(config: AgentConfig, num_results=10) -> BaseTool:

    embedder = SelfImplemented(config.embedder)
    rag = Rag[EmbeddingMetadata](
        config.vector_db_url, embedder, num_results=num_results
    )

    @tool(description=description, args_schema=RagInput)
    async def invoke_rag(
        query: str,
        runtime: ToolRuntime[AgentContext, AgentState[ResponseSchema]],
    ) -> Sequence[str]:

        logger.debug(f"{query=}")

        query_result = await rag(
            [query], tenant=runtime.context.tenant, database=runtime.context.database
        )
        metadata_lists = query_result.metadatas
        if metadata_lists is None:
            # error of chroma
            raise RuntimeError("documents not in chroma query results")

        texts = _get_file_chunks(metadata_lists[0], runtime.context.db)

        return texts

    return invoke_rag
