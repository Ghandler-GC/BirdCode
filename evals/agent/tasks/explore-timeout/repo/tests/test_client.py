import unittest

from netclient.client import Client


class ClientTest(unittest.TestCase):
    def test_url(self):
        self.assertEqual(Client().request_plan("/v1/items")["url"], "https://api.example.invalid/v1/items")

    def test_attempts(self):
        self.assertEqual(Client().request_plan("x")["attempts"], 3)


if __name__ == "__main__":
    unittest.main()
