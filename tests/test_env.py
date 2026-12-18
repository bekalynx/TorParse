import asyncio

import psycopg
import pytest

from torparse.settings import load
from torparse.torpool import TorPool


def test_postgres_reachable(db_url):
    with psycopg.connect(db_url, connect_timeout=5) as conn:
        assert conn.execute("select 1").fetchone() == (1,)


def test_settings_defaults():
    s = load()
    assert s.proxies and s.proxies[0].startswith("socks5h://")  # socks5h = Tor resolves DNS


@pytest.mark.live
def test_every_tor_instance_reaches_onion_sites():
    pool = TorPool(load().proxies)
    asyncio.run(pool.probe_all())
    assert all(i.healthy for i in pool.instances)
