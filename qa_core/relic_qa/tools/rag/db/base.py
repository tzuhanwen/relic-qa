import logging

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    pass


@event.listens_for(Engine, "connect")
def set_sqlite_pragma(dbapi_connection, connection_record):
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def _init_db(engine: Engine):
    from . import entities

    Base.metadata.create_all(bind=engine)


def setup_db(url: str) -> sessionmaker[Session]:
    logger.debug(f"setting up db: {url}")

    engine = create_engine(url)
    _init_db(engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False)
