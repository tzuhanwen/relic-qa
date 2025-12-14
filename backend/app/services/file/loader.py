import logging
from pathlib import Path
from typing import Any, Generator, Sequence

from langchain_core.documents import Document
from relic_qa.ingest import iter_file_chunk

from app.types import File

type Filename = str

logger = logging.getLogger(__name__)


class DocumentsPreparer:
    """iterate files in a directory"""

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
                for chunk in iter_file_chunk(file_path):
                    chunk.metadata |= {
                        "source": path.as_posix(),
                    } | self.metadata

                    yield chunk
