"""Runtime settings from environment variables (defaults match scripts/dev_up.sh)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _proxies() -> list[str]:
    raw = os.environ.get("TORPARSE_PROXIES", ",".join(f"socks5h://127.0.0.1:{p}" for p in range(9060, 9064)))
    return [p.strip() for p in raw.split(",") if p.strip()]


@dataclass(frozen=True)
class Settings:
    database_url: str = field(
        default_factory=lambda: os.environ.get(
            "TORPARSE_DATABASE_URL", "postgresql://torparse@127.0.0.1:5433/torparse"))
    proxies: list[str] = field(default_factory=_proxies)
    data_dir: str = field(default_factory=lambda: os.environ.get("TORPARSE_DATA_DIR", "data"))
    # TorParse's own limit (pages + database + backups), and how much of the disk must
    # always stay free for everyone else on the machine.
    disk_budget_gb: float = field(default_factory=lambda: float(os.environ.get("TORPARSE_DISK_BUDGET_GB", "60")))
    min_free_gb: float = field(default_factory=lambda: float(os.environ.get("TORPARSE_MIN_FREE_GB", "20")))
    # Shell command that gets an alert text on stdin, e.g. a mail or chat script.
    alert_command: str = field(default_factory=lambda: os.environ.get("TORPARSE_ALERT_COMMAND", ""))


def load() -> Settings:
    return Settings()
