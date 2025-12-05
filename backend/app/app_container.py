import asyncio
from dataclasses import dataclass
from typing import Self

from relic_qa.agents import load_qa_agent, Agent
from relic_qa.types import Query

from .config import Config, load_config


@dataclass
class AppContainer:
    agent: Agent

    @classmethod
    async def create(cls, config: Config) -> Self:
        agent = await load_qa_agent(config.to_agent_config())

        return cls(agent=agent)


_container: AppContainer | None = None
_lock = asyncio.Lock()


async def get_container() -> AppContainer:
    global _container
    async with _lock:
        if _container is None:
            _container = await AppContainer.create(load_config())
        return _container
