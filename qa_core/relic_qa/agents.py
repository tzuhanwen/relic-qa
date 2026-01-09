from typing import Any, Mapping, TypeVar, TypeAlias, cast

from langchain_core.messages import SystemMessage
from langchain_core.tools import BaseTool
from langchain.chat_models import BaseChatModel
from langchain.agents import create_agent, AgentState
from langchain.agents.middleware.types import _InputAgentState, _OutputAgentState
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.typing import ContextT

from .types import ResponseSchema
from .configs import LLMConfig
from .llm import groq

Agent: TypeAlias = CompiledStateGraph[
    AgentState[ResponseSchema],
    ContextT,
    _InputAgentState,
    _OutputAgentState[ResponseSchema],
]


def build_qa_agent(
    llm_config: LLMConfig,
    tools: list[BaseTool] | None,
    llm_override: BaseChatModel | str | None = None,
    context_schema: type[ContextT] | None = None,
) -> Agent[ContextT]:

    if llm_override is not None:
        llm = llm_override
    else:
        llm = groq(llm_config)

    prompt = "You are a helpful QA assistant. Answer the user's question in 50 words. "

    agent: Agent[ContextT] = create_agent(
        llm,
        tools,
        system_prompt=prompt,
        context_schema=context_schema,
        # middleware=[check_messages],
        # response_format=ResponseSchema,  # don't use provider strategy when using groq
        # checkpointer=InMemorySaver(),
        name="qa_agent",
    )

    return agent
