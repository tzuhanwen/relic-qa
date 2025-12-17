import logging
import pytest
from pathlib import Path
from typing import Generator

from sqlalchemy.orm import Session

from app.db.base import setup_db


def pytest_configure():
    logging.getLogger("sqlalchemy").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.INFO)
    logging.getLogger("httpcore").setLevel(logging.INFO)
    logging.getLogger("asyncio").setLevel(logging.INFO)


@pytest.fixture
def db(tmp_path: Path) -> Generator[Session, None, None]:
    db_path = tmp_path / "test.db"
    Session = setup_db(f"sqlite:///{db_path}")

    db = Session()
    try:
        yield db
    finally:
        db.close()
