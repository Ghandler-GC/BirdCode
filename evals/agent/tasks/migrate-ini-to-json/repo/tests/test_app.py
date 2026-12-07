import unittest

from app.main import describe


class AppTest(unittest.TestCase):
    def test_describe(self):
        self.assertEqual(describe(), "127.0.0.1:8080 (production)")


if __name__ == "__main__":
    unittest.main()
