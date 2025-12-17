from abc import ABC
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field


class SourceBase(ABC):
    source_type: Any


class DiscordSource(BaseModel, SourceBase):
    source_type: Literal["discord"]
    guild_id: int | None
    channel_id: int
    author_id: int
    message_id: int | None = None


type AnySource = DiscordSource
type SourcePayload = Annotated[AnySource, Field(discriminator="source_type")]


class LLMPayload(BaseModel):
    source: SourcePayload
    query: str


class FilePayload(BaseModel):
    filename: str
    url: str
    content_type: str | None = None
