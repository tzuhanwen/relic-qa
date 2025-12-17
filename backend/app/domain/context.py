from dataclasses import dataclass


@dataclass
class TenantContext:
    id: int
    name: str


@dataclass
class SourceContext:
    platform: str
    group_id: str
    channel_id: str


@dataclass
class DatastoreContext:
    channel_id: str


@dataclass
class Context:
    tenant: TenantContext
    source: SourceContext
