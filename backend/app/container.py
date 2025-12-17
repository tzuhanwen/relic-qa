from dataclasses import dataclass
from typing import Self

from sqlalchemy.orm import Session, sessionmaker

from relic_qa.agents import Agent

from app.db.base import setup_db
from app.agent import AgentContext, get_chat_agent

from .config import Config, load_config


@dataclass
class AppContainer:
    agent: Agent[AgentContext]
    config: Config
    session_maker: sessionmaker

    @classmethod
    def create(cls, config: Config) -> Self:
        agent_config = config.to_agent_config()
        agent = get_chat_agent(agent_config)
        session_maker = setup_db(config.db_url)

        return cls(agent=agent, config=config, session_maker=session_maker)

    def make_session(self) -> Session:
        return self.session_maker()


_container: AppContainer | None = None


def setup_container() -> None:
    global _container
    _container = AppContainer.create(load_config())


def get_container() -> AppContainer:
    global _container
    assert _container is not None
    return _container
