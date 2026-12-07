import unittest

from shop.emails import greeting
from shop.orders import summary
from shop.report import customers

ADA = {"first": "Ada", "last": "Lovelace", "login": "ada"}
BOB = {"login": "bob"}


class ShopTest(unittest.TestCase):
    def test_summary(self):
        self.assertEqual(summary({"user": ADA, "items": ["tea"]}), "Ada Lovelace ordered tea")

    def test_greeting(self):
        self.assertEqual(greeting(BOB), "Hello bob,")

    def test_customers(self):
        orders = [{"user": BOB, "items": []}, {"user": ADA, "items": []}]
        self.assertEqual(customers(orders), ["Ada Lovelace", "bob"])


if __name__ == "__main__":
    unittest.main()
