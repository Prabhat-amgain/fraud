"""Shared async Neo4j driver (money-movement graph queries)."""
from neo4j import AsyncGraphDatabase
from app.config import settings

_driver = None


def get_neo4j():
    global _driver
    if _driver is None:
        _driver = AsyncGraphDatabase.driver(
            settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password)
        )
    return _driver
