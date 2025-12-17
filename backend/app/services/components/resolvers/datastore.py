from sqlalchemy.orm import Session

from app.db.repos import DatastoreRepo
from app.db.entities import Datastore
from app.domain.context import SourceContext, TenantContext


class DatastoreResolver:

    def __init__(self, db: Session):
        self.db = db
        self.datastore_repo = DatastoreRepo(self.db)

    def resolve(self, tenant: TenantContext, source: SourceContext) -> Datastore:
        name = f"knowledgebase-{source.channel_id}"
        datastore = self.datastore_repo.get_or_create(name, tenant)
        return datastore
