import logging
from typing import Sequence

from httpx import AsyncClient
from sqlalchemy.orm import Session

from relic_qa.configs import EmbedderConfig
from relic_qa.tools.rag import (
    DownloadableFile,
    RagSystem,
)

from app.api.payloads import SourcePayload
from app.db.entities import Datastore
from app.db.repos import FileRepo, FileSpec

from .resource import TenantResolver, DatastoreResolver, ChromaResolution

logger = logging.getLogger(__name__)


class RagResources:
    db: Session
    http_client: AsyncClient
    chroma: ChromaResolution
    embedder_config: EmbedderConfig


async def record_files(
    files: Sequence[DownloadableFile],
    message_id: str | None,
    sender_id: str,
    datastore: Datastore,
    chroma_resolution: ChromaResolution,
    db: Session,
    rag: RagSystem,
) -> bool:

    success_files = await rag.ingest_downloadable_files(
        files, chroma_resolution.tenant, chroma_resolution.database
    )

    if len(success_files) > 0:

        with db.begin():

            inserted_file_ids = FileRepo(db).insert_files_ignore_duplicates(
                [FileSpec(file.filename, file.hash) for file in success_files],
                datastore,
                message_id,
                sender_id,
            )
            logger.debug(f"{inserted_file_ids=}")

            if len(inserted_file_ids) == len(success_files):
                return True

    return False


async def list_datastore_filenames(
    payload: SourcePayload,
    db: Session,
) -> Sequence[str]:

    with db.begin():
        resolution = TenantResolver(db).resolve(payload)
        datastore = DatastoreResolver(db).resolve(resolution.tenant, resolution.source)

        files = FileRepo(db).list_by_datastore(datastore.id)

    return [file.filename for file in files]
