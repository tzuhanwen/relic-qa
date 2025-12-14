import logging
from pathlib import Path

from fastapi import HTTPException, Response
from pydantic import BaseModel
from relic_qa.vector_db.chroma import ChromaCollections, ChromaHttp

from app.types import File
from app.config import load_config
from app.services.file import download_files, IndexBuilder, DocumentsPreparer
from ..entrypoint_types import PayloadSource

logger = logging.getLogger(__name__)

config = load_config()

# early init ENV dependent objects
index_builder = IndexBuilder(config.embedder)


class FilesPayload(BaseModel):
    source: PayloadSource
    files: list[File]


async def process_files(payload: FilesPayload) -> Response:

    source = payload.source
    match source.source_type:

        case "discord":
            db_args = source.get_db_args()
            metadata = source.model_dump()

        case _:
            raise HTTPException(400, "invalid source type")

    temp_dir = await download_files(payload.files, save_dir=config.save_dir)
    logger.debug(f"files saved in `{temp_dir=}`, `{temp_dir.name=}`")

    collections = ChromaCollections(
        ChromaHttp(config.vector_db_url),
        tenant=db_args.tenant,
        database=db_args.database,
    )

    temp_path = Path(temp_dir.name)

    await index_builder.build_document_embeddings(
        DocumentsPreparer(payload.files, metadata, temp_path),
        collections,
    )

    return Response(status_code=200)
