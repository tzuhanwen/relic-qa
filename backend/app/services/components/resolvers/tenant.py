from dataclasses import dataclass
from typing import Self

from sqlalchemy.orm import Session

from app.api.payloads import SourcePayload
from app.db.entities import Source, Tenant
from app.db.repos import SourceRepo, TenantRepo
from app.domain.context import SourceContext, TenantContext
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
