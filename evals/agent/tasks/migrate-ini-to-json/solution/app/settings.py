"""Load settings."""

import json
from dataclasses import dataclass


@dataclass
class Settings:
    host: str
    port: int
    debug: bool


def load(path="settings.json"):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    server = data["server"]
    port, debug = server["port"], data["debug"]
    if not isinstance(port, int) or isinstance(port, bool):
        raise ValueError("server.port must be an integer")
    if not isinstance(debug, bool):
        raise ValueError("debug must be true or false")
    return Settings(host=server["host"], port=port, debug=debug)
