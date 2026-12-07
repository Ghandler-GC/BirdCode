import unittest
from pathlib import Path

import shop.users
from shop.emails import greeting
from shop.orders import summary


class RenameTest(unittest.TestCase):
    def test_new_name(self):
        self.assertEqual(shop.users.display_name({"login": "x"}), "x")

    def test_old_name_is_gone(self):
        self.assertFalse(hasattr(shop.users, "get_user_name"))
        for path in Path("shop").rglob("*.py"):
            self.assertNotIn("get_user_name", path.read_text(encoding="utf-8"), str(path))

    def test_callers_still_work(self):
        self.assertEqual(greeting({"first": "Ann", "login": "a"}), "Hello Ann,")
        self.assertEqual(summary({"user": {"login": "z"}, "items": ["a", "b"]}), "z ordered a, b")


if __name__ == "__main__":
    unittest.main()
