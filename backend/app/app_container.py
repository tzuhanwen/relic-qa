import asyncio
from dataclasses import dataclass
from typing import Self

from relic_qa.agents import load_qa_agent, Agent

from .config import Config, load_config


@dataclass
class AppContainer:
    agent: Agent
    config: Config

    @classmethod
    async def create(cls, config: Config) -> Self:
        agent = await load_qa_agent(config.to_agent_config())

        return cls(agent=agent, config=config)


_container: AppContainer | None = None
_lock = asyncio.Lock()


async def get_container() -> AppContainer:
    global _container
    async with _lock:
        if _container is None:
            _container = await AppContainer.create(load_config())
        return _container
