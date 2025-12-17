from relic_qa.agents import Agent, build_qa_agent
from relic_qa.configs import AgentConfig

from .rag import get_rag_tool
from .types import AgentContext


def get_chat_agent(config: AgentConfig) -> Agent[AgentContext]:

    rag_tool = get_rag_tool(config)

    agent = build_qa_agent(config, tools=[rag_tool], context_schema=AgentContext)
    return agent
