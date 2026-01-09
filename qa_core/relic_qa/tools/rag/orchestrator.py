from pathlib import Path
from typing import Sequence

import httpx
from langchain_core.tools import BaseTool

from relic_qa.types import Embedder
from relic_qa.vector_db.chroma import ChromaHttp, ChromaCollections

from .db.base import setup_db
from .db.repos import StoredFile, TextSpanRepo
from .file.ingest import (
    DownloadableFile,
    ingest_downloadable_files,
)
from .file._index import EmbeddingMetadata
from .rag import Rag, _get_rag_tool


class RagSystem:

    def __init__(
        self,
        vector_db_url: str,
        embedder: Embedder,
        httpx_client: httpx.AsyncClient,
        save_dir: Path,
        num_results: int = 10,
    ):
        self.embedder = embedder
        self.chroma = ChromaHttp(vector_db_url)
        self.rag = Rag(embedder, self._get_chunks, num_results=num_results)
        self.httpx_client = httpx_client
        self.save_dir = save_dir

        self._setup_metadata_db(save_dir)

    def _setup_metadata_db(self, save_dir: Path) -> None:
        save_dir.mkdir(parents=True, exist_ok=True)
        db_dir = save_dir / "metadata.db"
        self.session_maker = setup_db(f"sqlite:///{db_dir}")

    def _get_chunks(self, metadatas: Sequence[EmbeddingMetadata]) -> list[str]:
        spans = TextSpanRepo(self.session_maker()).get_text_span_file_content(
            [(m["partition_id"], m["text_span_idx"]) for m in metadatas]
        )
        return [span.content[span.start : span.end] for span in spans]

    async def ingest_downloadable_files(
        self,
        files: Sequence[DownloadableFile],
        tenant: str,
        database: str,
    ) -> Sequence[StoredFile]:
        collections = ChromaCollections(self.chroma, tenant, database)
        return await ingest_downloadable_files(
            files,
            self.httpx_client,
            self.embedder,
            self.session_maker(),
            collections,
            self.save_dir / "temps",
        )

    def get_tool(self) -> BaseTool:
        return _get_rag_tool(self.rag, self.chroma)
