import unittest
from datetime import date

from dates import parse_iso_date


class HiddenParseTest(unittest.TestCase):
    def test_whitespace(self):
        self.assertEqual(parse_iso_date("  2024-12-31\n"), date(2024, 12, 31))

    def test_rejects_other_formats(self):
        for text in ("2024-3-9", "2024/03/09", "24-03-09", "abcd-ef-gh", "2024-03-09x", ""):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_iso_date(text)

    def test_rejects_impossible_dates(self):
        with self.assertRaises(ValueError):
            parse_iso_date("2023-02-29")


if __name__ == "__main__":
    unittest.main()
