import unittest

from pagination import page_count, paginate


class HiddenPaginationTest(unittest.TestCase):
    def test_pages(self):
        items = list(range(7))
        self.assertEqual(paginate(items, 1, 3), [0, 1, 2])
        self.assertEqual(paginate(items, 2, 3), [3, 4, 5])
        self.assertEqual(paginate(items, 3, 3), [6])
        self.assertEqual(paginate(items, 4, 3), [])

    def test_page_count(self):
        self.assertEqual(page_count(7, 3), 3)
        self.assertEqual(page_count(6, 3), 2)
        self.assertEqual(page_count(1, 3), 1)
        self.assertEqual(page_count(0, 3), 0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            paginate([1], 0, 1)
        with self.assertRaises(ValueError):
            page_count(3, 0)


if __name__ == "__main__":
    unittest.main()
