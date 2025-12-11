from langchain_core.messages import SystemMessage
from langchain.chat_models import BaseChatModel
from langchain.agents import create_agent, AgentState
from langchain.agents.middleware.types import _InputAgentState, _OutputAgentState
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph


from .types import AgentContext, ResponseSchema
from .configs import AgentConfig
from .llm import groq
from .test.before_model import check_messages
from .tools import get_rag_tool

type Agent = CompiledStateGraph[
    AgentState[ResponseSchema],
    AgentContext,
    _InputAgentState,
    _OutputAgentState[ResponseSchema],
]


async def load_qa_agent(
    config: AgentConfig,
    llm_override: BaseChatModel | str | None = None,
) -> Agent:

    if llm_override is not None:
        llm = llm_override
    else:
        llm = groq(config.llm)

    rag_tool = get_rag_tool(config)

    prompt = "You are a helpful QA assistant. Answer the user's question in 50 words. "

    agent: Agent = create_agent(
        llm,
        [rag_tool],
        system_prompt=prompt,
        context_schema=AgentContext,
        middleware=[check_messages],
        # response_format=ResponseSchema,  # don't use provider strategy when using groq
        checkpointer=InMemorySaver(),
        name="qa_agent",
    )

    return agent
