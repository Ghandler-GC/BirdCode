import unittest
from datetime import date

from dates import parse_iso_date


class ParseTest(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(parse_iso_date("2024-03-09"), date(2024, 3, 9))


if __name__ == "__main__":
    unittest.main()
