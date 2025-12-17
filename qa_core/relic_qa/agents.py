from typing import Any, Mapping, TypeVar, TypeAlias, cast

from langchain_core.messages import SystemMessage
from langchain_core.tools import BaseTool
from langchain.chat_models import BaseChatModel
from langchain.agents import create_agent, AgentState
from langchain.agents.middleware.types import _InputAgentState, _OutputAgentState
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.typing import ContextT

from .types import AgentContext, ResponseSchema
from .configs import AgentConfig
from .llm import groq
from .test.before_model import check_messages
from .tools import get_rag_tool

Agent: TypeAlias = CompiledStateGraph[
    AgentState[ResponseSchema],
    ContextT,
    _InputAgentState,
    _OutputAgentState[ResponseSchema],
]


def build_qa_agent(
    config: AgentConfig,
    llm_override: BaseChatModel | str | None = None,
    tools: list[BaseTool] | None = None,
    context_schema: type[ContextT] | None = None,
) -> Agent[ContextT]:

    if llm_override is not None:
        llm = llm_override
    else:
        llm = groq(config.llm)

    if tools is None:
        rag_tool = get_rag_tool(config)
        tools = [rag_tool]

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
