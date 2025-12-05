import asyncio
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Generator, Iterable, Sequence

import httpx
from httpx import HTTPStatusError
from langchain_core.documents import Document
from relic_qa.configs import EmbedderConfig
from relic_qa.embedder import SelfImplemented
from relic_qa.tools.rag.utils import add_texts
from relic_qa.ingest import load_file
from relic_qa.vector_db.chroma import ChromaCollections

from .base_types import File

type Filename = str

logger = logging.getLogger(__name__)


async def _download(url: str, filepath: Path, client: httpx.AsyncClient) -> None:

    res = await client.get(url, follow_redirects=True)
    res.raise_for_status()

    logger.debug(f"{res.status_code=}")
    # logger.debug(f"{res.text=}")

    filepath.write_bytes(res.content)

    logger.debug(f"{filepath=}, {filepath.exists()}")


async def download_files(
    files: list[File], save_dir: Path | None = None
) -> TemporaryDirectory:

    temp_dir = TemporaryDirectory(dir=save_dir, delete=False)
    temp_path = Path(temp_dir.name)

    async with httpx.AsyncClient() as client:

        download_tasks = [
            _download(file.url, temp_path / file.filename, client) for file in files
        ]
        results = await asyncio.gather(*download_tasks, return_exceptions=True)

        for file, result in zip(files, results, strict=True):
            logger.debug(result)

            if isinstance(result, HTTPStatusError):
                response = result.response
                logger.error(
                    f"error occur when downloading file `{file.filename}`: "
                    f"[{response.status_code}] {response.text}"
                )
                continue

            if isinstance(result, Exception):
                raise result

    return temp_dir


class DocumentsPreparer:

    def __init__(
        self, files: Sequence[File], metadata: dict[str, Any], target_dir: Path
    ) -> None:

        self.files: dict[Filename, File] = {file.filename: file for file in files}
        self.metadata = metadata
        self.target_dir = target_dir

    def __iter__(self) -> Generator[Document, None, None]:

        for path, _dirs, files in self.target_dir.walk():
            for file in files:
                file_path = self.target_dir / path / file
                for chunk in load_file(file_path):
                    chunk.metadata |= {
                        "source": path.as_posix(),
                    } | self.metadata

                    yield chunk


class IndexBuilder:

    def __init__(self, embedder_config: EmbedderConfig) -> None:

        self.embedder = SelfImplemented(embedder_config)

    async def build_file_indices(
        self, documents: Iterable[Document], collections: ChromaCollections
    ) -> None:

        collection = await collections.ensure(self.embedder.model_name)
        await add_texts(documents, self.embedder, collection)
