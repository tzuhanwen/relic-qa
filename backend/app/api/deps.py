from collections.abc import Generator

from fastapi import Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.container import AppContainer, get_container
from app.domain.context import Context

from app.services import resource

from .payloads import SourcePayload


def get_db(
    container: AppContainer = Depends(get_container),
) -> Generator[Session, None, None]:
    db = container.make_session()
    try:
        yield db
    finally:
        db.close()


class HasSource(BaseModel):
    source: SourcePayload


def get_context(payload: HasSource, db: Session = Depends(get_db)) -> Context:
    return resource.get_context(payload.source, db)


def get_chroma(
    payload: HasSource,
    container: AppContainer = Depends(get_container),
    db: Session = Depends(get_db),
) -> resource.ChromaResolution:
    return resource.get_chroma_collections(payload.source, container.chroma, db)
