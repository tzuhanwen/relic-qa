import logging
from pathlib import Path
from typing import Generator, Iterable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


def split_each_documents(
    documents: Iterable[Document],
) -> Generator[Document, None, None]:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""],
    )

    for document in splitter.split_documents(documents):
        yield document


def iter_file_chunk(file_path: Path) -> Generator[Document, None, None]:
    """Load a code file"""

    text = file_path.read_text()

    doc = Document(
        page_content=text,
        metadata={
            "source": file_path.absolute().as_posix(),
            "filename": file_path.name,
        },
    )

    yield from split_each_documents([doc])


class SimpleDirectoryLoader:
    def __init__(self, target_dir: Path, suffixes: tuple[str, ...] = ("txt", "md")):
        self.target_dir = target_dir
        self.suffixes = self._process_suffixes(suffixes)

    @staticmethod
    def _process_suffixes(suffixes: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(
            f".{suffix}" if not suffix.startswith(".") else suffix
            for suffix in suffixes
        )

    def load(self) -> Generator[Document, None, None]:
        num_aggregated_files = 0
        for path in self.target_dir.rglob("*"):
            suffix = path.suffix.lower()
            if suffix in self.suffixes:
                logger.debug(f"detected file `{path=}`")
                num_aggregated_files += 1

                text = path.read_text()

                yield Document(
                    page_content=text,
                    metadata={
                        "source": path.absolute().as_posix(),
                        "filename": path.name,
                    },
                )

        logger.info(f"Loaded {num_aggregated_files} files in `{self.target_dir}`.")


def load_codes(dir_path: str) -> Generator[Document, None, None]:
    """Load all .py files under a directory."""

    loader = SimpleDirectoryLoader(Path(dir_path), suffixes=("py",))
    yield from split_each_documents(loader.load())
