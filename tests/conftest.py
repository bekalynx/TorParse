import os

import psycopg
import pytest

from torparse.db import migrate

TEST_DB = os.environ.get("TORPARSE_TEST_DATABASE_URL", "postgresql://torparse@127.0.0.1:5433/torparse_test")


def pytest_addoption(parser):
    parser.addoption("--heavy", action="store_true", help="run stress tests (hot and slow: not on a laptop)")
    parser.addoption("--live", action="store_true", help="run tests that need real Tor")


def pytest_collection_modifyitems(config, items):
    for kind in ("live", "heavy"):
        if not config.getoption(f"--{kind}"):
            for item in items:
                if kind in item.keywords:
                    item.add_marker(pytest.mark.skip(reason=f"needs --{kind}"))


@pytest.fixture
def db_url():
    return TEST_DB


@pytest.fixture
def fresh_db(db_url):
    """An empty, migrated database. Wipes it, so only ever a *_test database."""
    with psycopg.connect(db_url, autocommit=True) as conn:
        assert conn.info.dbname.endswith("_test")
        conn.execute("DROP SCHEMA public CASCADE")
        conn.execute("CREATE SCHEMA public")
        migrate(conn)
    return db_url
