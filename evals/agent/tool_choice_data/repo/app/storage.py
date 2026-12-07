"""Note storage."""

from app.config import load_config


def connect():
    url = load_config()["database_url"]
    return url
