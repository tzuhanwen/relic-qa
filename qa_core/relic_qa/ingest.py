import logging
from pathlib import Path
from typing import Generator

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


class SimpleDirectoryLoader:
    def __init__(self, root: str, suffixes: tuple[str, ...] = ("txt", "md")):
        self.root = Path(root).resolve()
        self.suffixes = self._process_suffixes(suffixes)

    @staticmethod
    def _process_suffixes(suffixes: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(
            f".{suffix}" if not suffix.startswith(".") else suffix
            for suffix in suffixes
        )

    def load(self) -> Generator[Document, None, None]:
        num_aggregated_files = 0
        for path in self.root.rglob("*"):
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

        logger.info(f"Loaded {num_aggregated_files} files in `{self.root}`.")


def load_codes(path: str) -> Generator[Document, None, None]:
    """Load all .py files under relic/ directory."""
    loader = SimpleDirectoryLoader(path, suffixes=("py",))
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""],
    )

    for document in splitter.split_documents(docs):
        yield document
