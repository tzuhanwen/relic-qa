from collections.abc import AsyncGenerator

from fastapi import Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.container import get_container
from app.domain.context import Context
from app.services.components.resolvers.tenant import TenantResolver

from .payloads import SourcePayload


async def get_db() -> AsyncGenerator[Session, None]:
    container = get_container()
    db = container.make_session()
    try:
        yield db
    finally:
        db.close()


class HasSource(BaseModel):
    source: SourcePayload


def get_context(payload: HasSource, db: Session = Depends(get_db)) -> Context:
    resolution = TenantResolver(db).resolve(payload.source)
    res = Context(tenant=resolution.tenant, source=resolution.source)

    return res
