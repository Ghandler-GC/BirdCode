"""Entry point."""

from app import settings


def describe():
    current = settings.load()
    mode = "debug" if current.debug else "production"
    return f"{current.host}:{current.port} ({mode})"
