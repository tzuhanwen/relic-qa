from textwrap import dedent
from typing import cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableLambda,
    RunnableSerializable,
)
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command

from ..base_types import Query
from .rag_types import RagDecision, RagDecisionRaw, RagState, ValidationState
from .policy import RagPolicy


def _query_to_fill(query: Query) -> dict[str, str]:
    return {"query": query}


_validate_prompt_template = ChatPromptTemplate.from_template(
    dedent(
        """
        Decide if the query requires Retrieval-Augmented Generation (RAG).

        Rules:
        - If the query references project-specific code, files, documents, configs, or prior conversations → RAG.
        - If the query requires private or non-general knowledge unavailable to the model → RAG.
        - If the query is answerable from general knowledge or reasoning alone → NO_RAG.

        Respond ONLY with:
        RAG
        NO_RAG
        """
    )
)


def get_validate_chain(
    validator: BaseChatModel,
) -> RunnableSerializable[Query, AIMessage]:
    chain = _query_to_fill | _validate_prompt_template | validator

    return chain


def _transform_state(input: RagState) -> ValidationState:
    return ValidationState(query=input["query"])


def _extract_query(state: ValidationState) -> Query:
    return state["query"]


def _update_rag_decision_raw(response: AIMessage) -> ValidationState:
    decision = response.content  # todo: ensure all types
    if decision not in ["RAG", "NO_RAG"]:
        decision = "UNKNOWN"

    # TODO: find a way that cast isn't needed
    decision = cast(RagDecisionRaw, decision)
    return ValidationState(decision_raw=decision)


def _add_rag_decision(state: ValidationState) -> ValidationState:
    raw = state["decision_raw"]
    if raw == "UNKNOWN":
        raw = "NO_RAG"

    return ValidationState(decision=raw)


def _pick_decision(state: ValidationState) -> Command[RagDecision]:
    decision = cast(RagDecision, state["decision"])
    return Command(goto=decision)


def get_validation_edge(
    validator: BaseChatModel,
    rag_policy: RagPolicy,
) -> RunnableSerializable[RagState, Command[RagDecision]]:
    ask_validator = (  # node with condition edge
        _extract_query | get_validate_chain(validator) | _update_rag_decision_raw
    )

    save_result = RunnableLambda(rag_policy.save_validation, name="save_result")

    graph = StateGraph(state_schema=ValidationState)

    graph.add_node("ask_validator", ask_validator)
    graph.add_edge(START, "ask_validator")

    graph.add_node("save_result", save_result)
    graph.add_node("add_decision", _add_rag_decision)
    graph.add_edge("ask_validator", "save_result")
    graph.add_edge("ask_validator", "add_decision")

    graph.add_edge("add_decision", END)

    runnable = _transform_state | graph.compile() | _pick_decision
    return runnable
