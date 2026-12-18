"""Neo4j connection management via the neo4j bolt driver."""
from __future__ import annotations

import logging
import os
from typing import Optional

from dotenv import load_dotenv
from neo4j import GraphDatabase, Driver

load_dotenv()
logger = logging.getLogger(__name__)

_driver: Optional[Driver] = None


def get_connection() -> Driver:
    """Return a shared Memgraph bolt driver (lazy-initialized)."""
    global _driver
    if _driver is None:
        host = os.getenv("NEO4J_HOST", "localhost")
        port = os.getenv("NEO4J_PORT", "7687")
        username = os.getenv("NEO4J_USERNAME", "neo4j")
        password = os.getenv("NEO4J_PASSWORD", "")

        uri = f"bolt://{host}:{port}"
        auth = (username, password)

        logger.info("Connecting to Neo4j at %s", uri)
        _driver = GraphDatabase.driver(uri, auth=auth)
    return _driver


def close_connection() -> None:
    global _driver
    if _driver:
        _driver.close()
        _driver = None


def run_query(cypher: str, params: Optional[dict] = None) -> list[dict]:
    """Execute a Cypher query and return results as a list of dicts."""
    driver = get_connection()
    with driver.session() as session:
        result = session.run(cypher, params or {})
        return [dict(record) for record in result]
