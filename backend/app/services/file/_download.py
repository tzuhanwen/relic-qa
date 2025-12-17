import asyncio
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from httpx import HTTPStatusError

from app.api.payloads import FilePayload

type Filename = str

logger = logging.getLogger(__name__)


async def _download_file(url: str, save_path: Path, client: httpx.AsyncClient) -> None:

    res = await client.get(url, follow_redirects=True)
    res.raise_for_status()

    logger.debug(f"{res.status_code=}")
    # logger.debug(f"{res.text=}")

    save_path.write_bytes(res.content)

    logger.debug(f"{save_path=}, {save_path.exists()}")


async def download_files(
    files: list[FilePayload],
    save_dir: Path | None = None,
    client: httpx.AsyncClient | None = None,
) -> TemporaryDirectory:

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
    if client is None:
        client = httpx.AsyncClient()

    temp_dir = TemporaryDirectory(dir=save_dir)
    temp_path = Path(temp_dir.name)

    async with client:

        download_tasks = [
            _download_file(file.url, temp_path / file.filename, client)
            for file in files
        ]
        results = await asyncio.gather(*download_tasks, return_exceptions=True)

        for file, result in zip(files, results, strict=True):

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
