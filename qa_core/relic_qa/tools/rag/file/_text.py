from typing import Any, Generator

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from relic_qa.types import TextSpan


class GenericTextSpanExtractor:

    method_name: str = __name__
    config: dict[str, Any]

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.config = {"chunk_size": chunk_size, "chunk_overlap": chunk_overlap}

    def __call__(
        self, text: str, content_type: str | None = None
    ) -> Generator[TextSpan, None, None]:

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
            add_start_index=True,
        )

        for document in splitter.split_documents([Document(text)]):
            start_pos = document.metadata["start_index"]
            end_pos = start_pos + len(document.page_content)
            yield TextSpan(start_pos, end_pos)
