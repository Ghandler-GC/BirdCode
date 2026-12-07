import unittest
from datetime import date

from app.parser import parse_date, parse_tags


class ParserTest(unittest.TestCase):
    def test_date(self):
        self.assertEquals(parse_date("2024-01-02"), date(2024, 1, 2))

    def test_tags(self):
        self.assertEquals(parse_tags("a, b,,c"), ["a", "b", "c"])


if __name__ == "__main__":
    unittest.main()
