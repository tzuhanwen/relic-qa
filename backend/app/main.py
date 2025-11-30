import logging
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from relic_qa.configs import AgentConfig
from relic_qa.qa_chain import load_qa_agent
from relic_qa.vector_db.chroma import ChromaCollections, ChromaHttp

from .base_types import File
from .config import load_config
from .file import download_files, IndexBuilder, DocumentsPreparer

logger = logging.getLogger(__name__)

config = load_config()

# early init ENV dependent objects
qa = load_qa_agent(config.to_agent_config())
index_builder = IndexBuilder(config.embedder)

app = FastAPI()


@app.get("/")
def root():
    return {"status": "ok"}


class LLMPayload(BaseModel):
    query: str


@app.post("/llm")
def llm(payload: LLMPayload) -> dict[str, Any]:

    # answer = qa.invoke(payload.query)
    answer = qa.invoke(payload.query)
    return {"reply": answer}


class DiscordPayload(BaseModel):
    source_type: Literal["discord"]
    guild_id: int | None
    channel_id: int
    author_id: int
    message_id: int
    files: list[File]


FilesPayload = Annotated[DiscordPayload, Field(discriminator="source_type")]


@app.post("/files")
async def process_files(payload: FilesPayload) -> None:

    match payload.source_type:

        case "discord":
            tenant = str(payload.guild_id) if payload.guild_id else None
            database = f"knowledgebase-{payload.channel_id}"
            metadata = {
                "guild_id": payload.guild_id,
                "channel_id": payload.channel_id,
                "author_id": payload.author_id,
                "message_id": payload.message_id,
            }

        case _:
            raise HTTPException(400, "invalid source type")

    temp_dir = await download_files(payload.files, save_dir=config.save_dir)
    logger.debug(f"files saved in `{temp_dir=}`, `{temp_dir.name=}`")

    collections = ChromaCollections(
        ChromaHttp(config.vector_db_url), tenant=tenant, database=database
    )

    temp_path = Path(temp_dir.name)

    await index_builder.build_file_indices(
        DocumentsPreparer(payload.files, metadata, temp_path),
        collections,
    )
