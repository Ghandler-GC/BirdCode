import unittest

from slug import slugify


class HiddenSlugTest(unittest.TestCase):
    def test_runs_collapse(self):
        self.assertEqual(slugify("Hello  World"), "hello-world")
        self.assertEqual(slugify("C++ & Python!"), "c-python")
        self.assertEqual(slugify("a--b__c"), "a-b-c")

    def test_edges(self):
        self.assertEqual(slugify("  Trim me  "), "trim-me")
        self.assertEqual(slugify("!!!"), "")


if __name__ == "__main__":
    unittest.main()
