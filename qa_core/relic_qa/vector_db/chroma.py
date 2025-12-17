import logging
from yarl import URL
from typing import Any, Iterable, Literal, Sequence, TypeAlias, TypeVar, cast

import httpx
from pydantic import BaseModel
from httpx import HTTPStatusError

CollectionId: TypeAlias = str

logger = logging.getLogger(__name__)


class ChromaHttp:
    def __init__(
        self,
        base_url: str = "http://localhost:5000",
        timeout: float = 10.0,
        version: str = "v2",
    ) -> None:
        self.base_url = base_url
        self.timeout = timeout
        self.version = version
        self.httpx = httpx.AsyncClient()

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

    async def exists(self, name: str) -> bool:
        res = await self.chroma.httpx.get(
            str(self.chroma.url_prefix / self.endpoint_path / name)
        )
        if res.is_success:
            return True
        if res.status_code == 404:
            return False
        res.raise_for_status()
        return False

    async def _create(self, name: str):
        res = await self.chroma.httpx.post(
            str(self.chroma.url_prefix / self.endpoint_path), json={"name": name}
        )
        res.raise_for_status()

    async def ensure(self, name: str) -> bool:
        if await self.exists(name):
            return True

        try:
            await self._create(name)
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

    def exists_sync(self, name: str) -> bool:
        res = httpx.get(str(self.chroma.url_prefix / self.endpoint_path / name))
        if res.is_success:
            return True
        if res.status_code == 404:
            return False
        res.raise_for_status()
        return False

    def _create_sync(self, name: str):
        res = httpx.post(
            str(self.chroma.url_prefix / self.endpoint_path), json={"name": name}
        )
        res.raise_for_status()

    def ensure_sync(self, name: str) -> bool:
        if self.exists_sync(name):
            return True

        try:
            self._create_sync(name)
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
        chroma: ChromaHttp,
        tenant: str | None = None,
        database: str | None = None,
    ) -> None:

        self.chroma = chroma
        self.tenant_name = tenant if tenant else "default_tenant"
        self.db_name = database if database else "default_database"
        self.tenant = _SimpleHierarchyManager("tenant", "tenants", chroma)
        self.database = _SimpleHierarchyManager(
            "database", f"tenants/{self.tenant_name}/databases", chroma
        )

    @property
    def _collections_path(self) -> URL:
        db_prefix = self.chroma.url_prefix / self.database.endpoint_path
        return db_prefix / self.db_name / "collections"

    def _create_sync(self, collection_name: str) -> str:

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

    def ensure_sync(self, collection_name: str) -> "ChromaCollection":
        self.tenant.ensure_sync(self.tenant_name)
        self.database.ensure_sync(self.db_name)

        collection_id = self._create_sync(collection_name)

        return ChromaCollection(
            collection_name, collection_id, self.tenant_name, self.db_name, self.chroma
        )

    async def list(self) -> list[dict[str, Any]]:
        res = await self.chroma.httpx.get(str(self._collections_path))
        res.raise_for_status()
        return res.json()

    async def delete_collection(self, collection_name: str) -> bool:
        res = await self.chroma.httpx.delete(
            str(self._collections_path / collection_name)
        )
        if res.is_success:
            return True
        if res.status_code == 404:
            return True

        res.raise_for_status()
        return False

    async def _create(self, collection_name: str) -> str:

        payload = {
            "get_or_create": True,
            "name": collection_name,
        }
        db_prefix = self.chroma.url_prefix / self.database.endpoint_path
        res = await self.chroma.httpx.post(
            str(db_prefix / self.db_name / "collections"),
            json=payload,
        )

        if not res.is_success:
            logger.error(f"fail on collection creation, {res.text=}")

        res.raise_for_status()
        return res.json()["id"]

    async def ensure(self, collection_name: str) -> "ChromaCollection":
        await self.tenant.ensure(self.tenant_name)
        await self.database.ensure(self.db_name)

        collection_id = await self._create(collection_name)

        return ChromaCollection(
            collection_name, collection_id, self.tenant_name, self.db_name, self.chroma
        )


type Metadata[valueT: Any] = dict[str, valueT]
MetadataT = TypeVar("MetadataT", bound=dict)


class QueryResult[MetadataT](BaseModel):
    ids: list[list[str]]
    included: (
        list[
            Literal["documents", "embeddings", "metadatas", "distances", "uris", "data"]
        ]
        | None
    ) = None
    embeddings: list[list[Sequence[float]]] | None = None
    documents: list[list[str | None]] | None = None
    uris: list[list[str]] | None = None
    data: list[Any] | None = None
    metadatas: list[list[MetadataT]] | None = None
    distances: list[list[float]] | None = None


class ChromaCollection[MetadataT]:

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

    async def add(
        self,
        ids: Iterable[str],
        documents: Iterable[str] | None,
        embeddings: Iterable[Sequence[float]],
        metadatas: Iterable[MetadataT] | None = None,
    ) -> None:
        """Add vectors to Chroma"""

        payload: dict[str, Any] = {
            "ids": list(ids),
            "documents": list(documents) if isinstance(documents, Iterable) else None,
            "embeddings": list(embeddings),
        }

        if isinstance(metadatas, Iterable):
            payload["metadatas"] = list(metadatas)

        res = await self.chroma.httpx.post(
            str(self._collection_prefix / "add"),
            json=payload,
            timeout=self.chroma.timeout,
        )
        res.raise_for_status()
        return res.json()

    async def query(
        self,
        query_embeddings: list[Sequence[float]],
        n_results: int = 5,
        include=["metadatas", "documents", "distances"],
    ) -> QueryResult[MetadataT]:
        payload = {
            "query_embeddings": query_embeddings,
            "n_results": n_results,
            "include": include,
        }
        res = await self.chroma.httpx.post(
            str(self._collection_prefix / "query"), json=payload
        )

        if res.status_code > 200:
            logger.error(res)

        logger.debug(res.content)

        result = QueryResult[dict[str, Any]].model_validate_json(res.content)

        return cast(QueryResult[MetadataT], result)

    async def count(self) -> int | None:
        res = await self.chroma.httpx.get(str(self._collection_prefix / "count"))
        if not res.is_success:
            return None
        return res.json()

    async def drop(self):
        """drop this collection"""

        res = await self.chroma.httpx.delete(
            str(self._collection_prefix.parent / self.collection)
        )
        res.raise_for_status()

    def add_sync(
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
