from dataclasses import dataclass
from typing import Self

from sqlalchemy.orm import Session

from relic_qa.vector_db.chroma import ChromaCollections, ChromaHttp

from app.api.payloads import SourcePayload
from app.db.entities import Source, Tenant, Datastore
from app.db.repos import SourceRepo, TenantRepo, DatastoreRepo
from app.domain.context import SourceContext, TenantContext, Context
from app.errors import UnsupportedSource


@dataclass
class TenantResolution:
    tenant: TenantContext
    source: SourceContext

    @classmethod
    def from_entities(cls, tenant: Tenant, source: Source, channel_id: str) -> Self:
        return cls(
            tenant=TenantContext(tenant.id, tenant.name),
            source=SourceContext(source.platform, source.group_id, channel_id),
        )


class TenantResolver:

    def __init__(self, db: Session) -> None:
        self.db = db
        self.repo = TenantRepo(db)

    def resolve(self, payload: SourcePayload) -> TenantResolution:
        channel_id = self._get_channel_id(payload)
        source = self._find_source(payload)
        if source:
            return TenantResolution.from_entities(source.tenant, source, channel_id)

        group_id = self._get_group_id(payload)
        tenant, _ = self.repo.get_or_create(name=group_id)

        source = Source(
            tenant_id=tenant.id, platform=payload.source_type, group_id=group_id
        )
        tenant.sources.append(source)

        self.db.flush()

        return TenantResolution.from_entities(tenant, source, channel_id)

    def _find_source(self, payload: SourcePayload) -> Source | None:

        group_id = self._get_group_id(payload)

        result = SourceRepo(self.db).find_by_platform_and_group_id(
            payload.source_type, group_id
        )
        return result

    def _get_group_id(self, payload: SourcePayload) -> str:

        match payload.source_type:

            case "discord":
                if payload.guild_id:
                    return f"discord_guild-{payload.guild_id}"
                else:
                    return f"discord_user-{payload.guild_id}"

            case _:
                raise UnsupportedSource(payload.source_type)

    def _get_channel_id(self, payload: SourcePayload) -> str:

        match payload.source_type:
            case "discord":
                return str(payload.channel_id)

            case _:
                raise UnsupportedSource(payload.source_type)


class DatastoreResolver:

    def __init__(self, db: Session):
        self.db = db
        self.datastore_repo = DatastoreRepo(self.db)

    def resolve(self, tenant: TenantContext, source: SourceContext) -> Datastore:
        name = f"knowledgebase-{source.channel_id}"
        datastore = self.datastore_repo.get_or_create(name, tenant)
        return datastore


def get_context(source: SourcePayload, db: Session) -> Context:
    resolution = TenantResolver(db).resolve(source)
    res = Context(tenant=resolution.tenant, source=resolution.source)
    return res


@dataclass
class ContextWithDatastore:
    tenant: TenantContext
    source: SourceContext
    datastore: Datastore


def get_datastore(source: SourcePayload, db: Session) -> ContextWithDatastore:

    with db.begin():
        resolution = TenantResolver(db).resolve(source)
        datastore = DatastoreResolver(db).resolve(resolution.tenant, resolution.source)

        return ContextWithDatastore(resolution.tenant, resolution.source, datastore)


@dataclass
class ChromaResolution:
    tenant: str
    database: str


def get_chroma_resolution(context: ContextWithDatastore) -> ChromaResolution:

    return ChromaResolution(
        tenant=context.tenant.name,
        database=context.datastore.name,
    )
