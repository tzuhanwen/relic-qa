import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import httpx
from sqlalchemy.orm import Session

from relic_qa.types import Embedder
from relic_qa.vector_db.chroma import ChromaCollections

from ..db import StoredFile
from ._download import DownloadableFile, download_files
from ._index import FileIndexer
from ._text import GenericTextSpanExtractor

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FileIndexerResources:
    db: Session
    collections: ChromaCollections
    embedder: Embedder


async def ingest_downloadable_files(
    files: Sequence[DownloadableFile],
    client: httpx.AsyncClient,
    embedder: Embedder,
    db: Session,
    collections: ChromaCollections,
    save_dir: Path | None = None,
) -> Sequence[StoredFile]:

    temp_dir = await download_files(files, save_dir=save_dir, client=client)
    logger.debug(f"files saved in `{temp_dir=}`, `{temp_dir.name=}`")

    file_indexer = FileIndexer(GenericTextSpanExtractor(), embedder)

    stored_files = await file_indexer.build_index(
        filenames=[file.filename for file in files],
        file_dir=Path(temp_dir.name),
        db=db,
        collections=collections,
    )

    return stored_files


async def ingest_local_dir(
    target_dir: Path,
    embedder: Embedder,
    db: Session,
    collections: ChromaCollections,
) -> Sequence[StoredFile]:

    filenames = [
        (dir_ / filename).as_posix()
        for dir_, _subdirs, filenames in target_dir.walk()
        for filename in filenames
    ]

    file_indexer = FileIndexer(GenericTextSpanExtractor(), embedder)

    stored_files = await file_indexer.build_index(
        filenames=filenames,
        file_dir=target_dir,
        db=db,
        collections=collections,
    )

    return stored_files
