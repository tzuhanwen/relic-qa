from collections.abc import Generator

from fastapi import Depends, Query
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


def get_datastore(
    payload: HasSource, db: Session = Depends(get_db)
) -> resource.ContextWithDatastore:
    return resource.get_datastore(payload.source, db)


def get_chroma_resolution(
    db: Session = Depends(get_db),
    context: resource.ContextWithDatastore = Depends(get_datastore),
) -> resource.ChromaResolution:
    # TODO: remove db, an implicit transaction will start for current version
    with db.begin():
        return resource.get_chroma_resolution(context)
