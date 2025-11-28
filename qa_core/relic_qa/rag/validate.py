from textwrap import dedent
from typing import TypeAlias

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableSerializable,
)

from ..base_types import Query
from .rag_types import Decision

ValidatorDecision: TypeAlias = Decision


def _query_to_fill(query: Query) -> dict[str, str]:
    return {"query": query}


_validate_prompt_template = ChatPromptTemplate.from_template(
    dedent(
        """Decide if the following query requires RAG.

        Rules:
        - If the query refers to any past code, documents, data, or context that is NOT included here → classify as "RAG".
        - If the query requires external knowledge (facts, API details, repo content, domain info) → "RAG".
        - All other cases → "NO_RAG".

        Respond with ONLY:
        RAG
        or
        NO_RAG

        Query: {query}
        """
    )
)


def _decide_to_rag(response: AIMessage) -> ValidatorDecision:
    content = response.content
    if content not in ["RAG", "NO_RAG"]:  # TODO: ensure all types
        return None
    return True if content == "RAG" else False


def get_validate_chain(
    validator: BaseChatModel,
) -> RunnableSerializable[Query, ValidatorDecision]:
    """Return None when the validator’s response cannot be parsed."""

    return _query_to_fill | _validate_prompt_template | validator | _decide_to_rag
