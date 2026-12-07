"""Client configuration."""

DEFAULTS = {
    "timeout_seconds": 10,
    "retries": 2,
    "base_url": "https://api.example.invalid",
    "user_agent": "netclient/1.0",
}


class Config:
    def __init__(self, overrides=None):
        self._values = {**DEFAULTS, **(overrides or {})}

    def get(self, key, default=None):
        return self._values.get(key, default)
