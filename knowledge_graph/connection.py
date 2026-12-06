"""Single reused Neo4j driver (closed on exit) and session helpers."""
import atexit
from typing import Optional

from neo4j import GraphDatabase, READ_ACCESS, WRITE_ACCESS, Driver, Session

from config import settings

_driver: Optional[Driver] = None


def get_driver() -> Driver:
    """Return one shared driver, creating it on first use."""
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(
            settings.NEO4J_URI,
            auth=(settings.NEO4J_USERNAME, settings.NEO4J_PASSWORD),
        )
    return _driver


def close_driver() -> None:
    global _driver
    if _driver is not None:
        _driver.close()
        _driver = None


atexit.register(close_driver)


def read_session() -> Session:
    """Read-only session: used by the query tool."""
    return get_driver().session(
        database=settings.NEO4J_DATABASE, default_access_mode=READ_ACCESS
    )


def write_session() -> Session:
    """Write session: used only by schema.py / populate.py."""
    return get_driver().session(
        database=settings.NEO4J_DATABASE, default_access_mode=WRITE_ACCESS
    )
