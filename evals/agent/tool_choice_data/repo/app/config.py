"""Configuration."""

import os


def load_config():
    return {
        "database_url": os.environ.get("DATABASE_URL", "sqlite:///notes.db"),
        "port": 8000,
    }
