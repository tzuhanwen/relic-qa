import os
from typing import Generator

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class SimpleDirectoryLoader:
    def __init__(self, root: str, suffixes=("txt", "md")):
        self.root = root
        self.suffixes = suffixes

    def load(self) -> list[Document]:
        docs = []

        for dirpath, _, filenames in os.walk(self.root):
            for fname in filenames:
                if not fname.lower().endswith(self.suffixes):
                    continue

                path = os.path.join(dirpath, fname)
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()

                docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": path,
                            "filename": fname,
                        },
                    )
                )

        return docs


def load_codes(path: str) -> Generator[str, None, None]:
    """Load all .py files under relic/ directory."""
    loader = SimpleDirectoryLoader(path, suffixes=("py",))
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""],
    )

    for document in splitter.split_documents(docs):
        yield document.page_content
