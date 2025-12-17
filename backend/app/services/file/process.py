import logging
from pathlib import Path

import httpx
from pydantic import BaseModel
from sqlalchemy.orm import Session

from relic_qa.vector_db.chroma import ChromaCollections, ChromaHttp

from app.api.payloads import FilePayload, SourcePayload
from app.config import load_config
from app.domain.text import GenericTextSpanExtractor
from app.services.components.resolvers import DatastoreResolver, TenantResolver

from ._download import download_files
from ._index import IndexBuilder

logger = logging.getLogger(__name__)

config = load_config()

# early init ENV dependent objects
index_builder = IndexBuilder(GenericTextSpanExtractor(), config.embedder)


class FilesPayload(BaseModel):
    source: SourcePayload
    files: list[FilePayload]


async def process_file_urls(
    payload: FilesPayload,
    db: Session,
    client: httpx.AsyncClient | None = None,
    chroma: ChromaHttp | None = None,
) -> bool:

    if chroma is None:
        chroma = ChromaHttp(config.vector_db_url)

    source = payload.source

    with db.begin():
        resolution = TenantResolver(db).resolve(source)
        datastore = DatastoreResolver(db).resolve(resolution.tenant, resolution.source)

        collections = ChromaCollections(
            chroma,
            tenant=resolution.tenant.name,
            database=datastore.name,
        )

    temp_dir = await download_files(
        payload.files, save_dir=config.save_dir, client=client
    )
    logger.debug(f"files saved in `{temp_dir=}`, `{temp_dir.name=}`")

    message_id = str(source.message_id) if source.message_id is not None else None
    await index_builder.build_index(
        payloads=payload.files,
        file_dir=Path(temp_dir.name),
        message_id=message_id,
        sender_id=str(source.author_id),
        db=db,
        datastore=datastore,
        collections=collections,
    )

    return True
