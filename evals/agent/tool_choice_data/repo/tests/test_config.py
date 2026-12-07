import unittest

from app.config import load_config


class ConfigTest(unittest.TestCase):
    def test_port(self):
        self.assertEqual(load_config()["port"], 8000)


if __name__ == "__main__":
    unittest.main()
