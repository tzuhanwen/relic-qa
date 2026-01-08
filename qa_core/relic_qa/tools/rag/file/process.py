import logging
from dataclasses import dataclass
from pathlib import Path

import httpx
from pydantic import BaseModel
from sqlalchemy.orm import Session

from relic_qa.vector_db.chroma import ChromaCollections

from app.api.payloads import FilePayload, SourcePayload
from app.config import load_config
from app.db.entities import Datastore
from app.domain.text import GenericTextSpanExtractor

from ._download import download_files
from ._index import FileIndexer

logger = logging.getLogger(__name__)

config = load_config()

# early init ENV dependent objects
file_indexer = FileIndexer(GenericTextSpanExtractor(), config.embedder)


class FilesPayload(BaseModel):
    source: SourcePayload
    files: list[FilePayload]


@dataclass(frozen=True)
class FileIndexerResources:
    db: Session
    datastore: Datastore
    collections: ChromaCollections


async def process_file_urls(
    payload: FilesPayload,
    client: httpx.AsyncClient,
    indexer_resources: FileIndexerResources,
) -> bool:

    source = payload.source

    temp_dir = await download_files(
        payload.files, save_dir=config.save_dir, client=client
    )
    logger.debug(f"files saved in `{temp_dir=}`, `{temp_dir.name=}`")

    message_id = str(source.message_id) if source.message_id is not None else None
    await file_indexer.build_index(
        payloads=payload.files,
        file_dir=Path(temp_dir.name),
        message_id=message_id,
        sender_id=str(source.author_id),
        db=indexer_resources.db,
        datastore=indexer_resources.datastore,
        collections=indexer_resources.collections,
    )

    return True
