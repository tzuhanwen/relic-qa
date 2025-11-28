import logging
from yarl import URL
from typing import Any, Literal, Sequence, TypeAlias

import httpx
from pydantic import BaseModel
from httpx import HTTPStatusError

CollectionId: TypeAlias = str

logger = logging.getLogger(__name__)


class ChromaHttp:
    def __init__(
        self,
        base_url: str,
        timeout: float = 10.0,
        version: str = "v2",
    ) -> None:
        self.base_url = base_url
        self.timeout = timeout
        self.version = version

    @property
    def url_prefix(self) -> URL:
        return URL(f"{self.base_url}/api/{self.version}")


class _SimpleHierarchyManager:
    """works on tenants and database"""

    def __init__(
        self, hierarchy_name: str, endpoint_path: str, chroma: ChromaHttp
    ) -> None:
        self.hierarchy_name = hierarchy_name
        self.endpoint_path = endpoint_path
        self.chroma = chroma

    def _create(self, name: str):
        res = httpx.post(
            str(self.chroma.url_prefix / self.endpoint_path), json={"name": name}
        )
        res.raise_for_status()

    def exists(self, name: str) -> bool:
        res = httpx.get(str(self.chroma.url_prefix / self.endpoint_path / name))
        if res.is_success:
            return True
        if res.status_code == 404:
            return False
        res.raise_for_status()
        return False

    def ensure(self, name: str) -> bool:
        if self.exists(name):
            return True

        try:
            self._create(name)
        except HTTPStatusError as e:
            res = e.response
            if res.status_code == 409:
                message = res.json()["message"]
                logger.info(
                    f"error `{res.status_code}` on create of "
                    f"`{self.hierarchy_name}:{name}`: {message}"
                )
            else:
                raise

        return False


class ChromaCollections:
    def __init__(
        self,
        base_url: str,
        tenant: str = "default_tenant",
        database: str = "default_database",
        timeout: float = 10.0,
        version: str = "v2",
    ) -> None:

        self.base_url = base_url
        self.tenant_name = tenant
        self.db_name = database

        chroma = ChromaHttp(
            base_url,
            timeout,
            version,
        )
        self.chroma = chroma
        self.tenant = _SimpleHierarchyManager("tenant", "tenants", chroma)
        self.database = _SimpleHierarchyManager(
            "database", f"tenants/{tenant}/databases", chroma
        )

    @property
    def _collections_path(self) -> URL:
        db_prefix = self.chroma.url_prefix / self.database.endpoint_path
        return db_prefix / self.db_name / "collections"

    def _create(self, collection_name: str) -> str:

        payload = {
            "configuration": None,
            "get_or_create": True,
            "metadata": None,
            "name": collection_name,
            "schema": None,
        }
        db_prefix = self.chroma.url_prefix / self.database.endpoint_path
        res = httpx.post(
            str(db_prefix / self.db_name / "collections"),
            json=payload,
        )

        res.raise_for_status()
        return res.json()["id"]

    def ensure(self, collection_name: str) -> "ChromaCollection":
        self.tenant.ensure(self.tenant_name)
        self.database.ensure(self.db_name)

        collection_id = self._create(collection_name)

        return ChromaCollection(
            collection_name, collection_id, self.tenant_name, self.db_name, self.chroma
        )

    def list(self) -> list[dict[str, Any]]:
        res = httpx.get(str(self._collections_path))
        res.raise_for_status()
        return res.json()

    def delete_collection(self, collection_name: str) -> bool:
        res = httpx.delete(str(self._collections_path / collection_name))
        if res.is_success:
            return True
        if res.status_code == 404:
            return True

        res.raise_for_status()
        return False


class QueryResult(BaseModel):
    ids: list[list[str]]
    included: (
        list[
            Literal["documents", "embeddings", "metadatas", "distances", "uris", "data"]
        ]
        | None
    ) = None
    embeddings: list[list[Sequence[float]]] | None = None
    documents: list[list[str]] | None = None
    uris: list[list[str]] | None = None
    data: list[Any] | None = None
    metadatas: list[list[dict[str, Any]]] | None = None
    distances: list[list[float]] | None = None


class ChromaCollection:

    def __init__(
        self, collection: str, id: str, tenant: str, database: str, chroma: ChromaHttp
    ) -> None:
        self.tenant = tenant
        self.database = database
        self.collection = collection
        self.id = id
        self.chroma = chroma

    @property
    def _collection_prefix(self) -> URL:
        return (
            self.chroma.url_prefix
            / "tenants"
            / self.tenant
            / "databases"
            / self.database
            / "collections"
            / self.id
        )

    def add(
        self,
        ids: list[str],
        documents: list[str],
        embeddings: list[Sequence[float]],
        metadatas: list[dict] | None = None,
    ) -> Any:
        """Add vectors to Chroma"""

        payload = {
            "ids": ids,
            "documents": documents,
            "embeddings": embeddings,
        }

        if metadatas:
            payload["metadatas"] = metadatas

        res = httpx.post(
            str(self._collection_prefix / "add"),
            json=payload,
            timeout=self.chroma.timeout,
        )
        res.raise_for_status()
        return res.json()

    def query(
        self,
        query_embeddings: list[Sequence[float]],
        n_results: int = 5,
        include=["metadatas", "documents", "distances"],
    ) -> QueryResult:
        payload = {
            "query_embeddings": query_embeddings,
            "n_results": n_results,
            "include": include,
        }
        res = httpx.post(str(self._collection_prefix / "query"), json=payload)

        if res.status_code > 200:
            logger.error(res)

        return QueryResult.model_validate_json(res.content)

    def count(self) -> int | None:
        res = httpx.get(str(self._collection_prefix / "count"))
        if not res.is_success:
            return None
        return res.json()

    def drop(self):
        """drop this collection"""

        res = httpx.delete(str(self._collection_prefix.parent / self.collection))
        res.raise_for_status()
        return res
