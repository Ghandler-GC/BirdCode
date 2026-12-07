"""The client object."""

from netclient.config import Config
from netclient.headers import default_headers
from netclient.retry import RetryPolicy
from netclient.urls import join


class Client:
    def __init__(self, config=None):
        self.config = config or Config()
        self.timeout = self.config.get("timeout_seconds")
        self.retry = RetryPolicy(self.config.get("retries", 0))
        self.headers = default_headers(self.config)

    def request_plan(self, path):
        """What a request would do, without sending it."""
        return {
            "url": join(self.config.get("base_url"), path),
            "timeout": self.timeout,
            "attempts": 1 + self.retry.retries,
            "headers": self.headers,
        }
