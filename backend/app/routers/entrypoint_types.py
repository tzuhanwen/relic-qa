from abc import ABC, abstractmethod
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, Field


class DatabaseArgs(BaseModel):
    tenant: str
    database: str


class SourceBase(ABC):
    source_type: Any

    @abstractmethod
    def get_db_args(self) -> DatabaseArgs: ...


class DiscordSource(BaseModel, SourceBase):
    source_type: Literal["discord"]
    guild_id: int | None
    channel_id: int
    author_id: int
    message_id: int

    def get_db_args(self) -> DatabaseArgs:
        if self.guild_id:
            tenant = f"discord_guild-{self.guild_id}"
        else:
            tenant = f"discord_user-{self.author_id}"

        database = f"knowledgebase-{self.channel_id}"

        return DatabaseArgs(
            tenant=tenant,
            database=database,
        )


type PayloadSource = Annotated[DiscordSource, Field(discriminator="source_type")]
