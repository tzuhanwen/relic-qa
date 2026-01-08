import json
import logging
from dataclasses import dataclass
from pathlib import Path

from langchain.agents.middleware.types import _InputAgentState
from langchain_core.messages import HumanMessage
from langsmith import traceable
from sqlalchemy.orm import Session

from relic_qa.agents import Agent, build_qa_agent
from relic_qa.configs import AgentConfig
from relic_qa.tools.rag import get_rag_tool

from app.domain.context import Context

logger = logging.getLogger(__name__)


@dataclass
class AgentContext:
    tenant: str  # used for rag
    database: str  # used for rag
    db: Session


def compose_agent(config: AgentConfig) -> Agent[AgentContext]:

    rag_tool = get_rag_tool(config)

    agent = build_qa_agent(config, tools=[rag_tool], context_schema=AgentContext)
    return agent


class StepWriter:  # only for debug

    def __init__(self, dir: Path | str) -> None:

        temp_dir = Path(dir) / "temp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir = temp_dir
        self.i = 0

    def write(self, text: str) -> None:
        temp_file_path = self.temp_dir / f"chunk_{self.i}.py"
        temp_file_path.write_text(json.dumps(text))
        self.i += 1


@traceable
async def invoke_agent(
    query: str, context: Context, agent: Agent[AgentContext], db: Session
) -> str:

    agent_input = _InputAgentState(messages=[HumanMessage(query)])

    datastore = DatastoreResolver(db).resolve(context.tenant, context.source)
    agent_context = AgentContext(
        tenant=context.tenant.name,
        database=datastore.name,
        db=db,
    )
    # thread_id = f"{agent_context.tenant}/{agent_context.database}"

    # stream = agent.astream(
    #     agent_input,
    #     context=agent_context,
    #     # config={"configurable": {"thread_id": thread_id}},
    #     stream_mode="values",
    # )

    # from app.container import get_container
    # writer = StepWriter(get_container().config.save_dir)  # for debug only

    # chunk = None
    # async for chunk in stream:
    #     writer.write(str(chunk))

    # if chunk is not None:
    #     logger.debug(chunk)

    # return str(chunk)

    result = await agent.ainvoke(
        agent_input,
        context=agent_context,
        # config={"configurable": {"thread_id": thread_id}},
    )
    response = result["messages"][-1].content

    logger.debug(response)

    return response
