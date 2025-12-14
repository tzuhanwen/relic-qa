import logging
from typing import Iterable

from langchain_core.documents import Document
from relic_qa.configs import EmbedderConfig
from relic_qa.embedder import SelfImplemented
from relic_qa.tools.rag.utils import add_texts
from relic_qa.vector_db.chroma import ChromaCollections


type Filename = str

logger = logging.getLogger(__name__)


class IndexBuilder:

    def __init__(self, embedder_config: EmbedderConfig) -> None:

        self.embedder = SelfImplemented(embedder_config)

    async def build_document_embeddings(
        self, documents: Iterable[Document], collections: ChromaCollections
    ) -> None:

        collection = await collections.ensure(self.embedder.model_name)
        await add_texts(documents, self.embedder, collection)
