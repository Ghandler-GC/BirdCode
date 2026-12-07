import unittest

from netclient.client import Client
from netclient.config import Config


class TimeoutTest(unittest.TestCase):
    def test_default(self):
        self.assertEqual(Client().request_plan("x")["timeout"], 10)

    def test_override(self):
        client = Client(Config({"timeout_seconds": 30}))
        self.assertEqual(client.request_plan("x")["timeout"], 30)

    def test_other_settings_unchanged(self):
        client = Client(Config({"timeout_seconds": 30, "retries": 0}))
        self.assertEqual(client.request_plan("x")["attempts"], 1)


if __name__ == "__main__":
    unittest.main()
