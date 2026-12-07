import unittest

from slug import slugify


class RegressionTest(unittest.TestCase):
    def test_repeated_separators(self):
        self.assertEqual(slugify("Hello  World"), "hello-world")


if __name__ == "__main__":
    unittest.main()
