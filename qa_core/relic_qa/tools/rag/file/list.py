import logging
from typing import Sequence

from sqlalchemy.orm import Session

from app.api.payloads import SourcePayload
from app.db.repos import FileRepo

from ..components.resolvers import DatastoreResolver, TenantResolver


logger = logging.getLogger(__name__)


async def list_datastore_filenames(
    payload: SourcePayload,
    db: Session,
) -> Sequence[str]:

    with db.begin():
        resolution = TenantResolver(db).resolve(payload)
        datastore = DatastoreResolver(db).resolve(resolution.tenant, resolution.source)

        files = FileRepo(db).list_by_datastore(datastore.id)

    return [file.filename for file in files]
