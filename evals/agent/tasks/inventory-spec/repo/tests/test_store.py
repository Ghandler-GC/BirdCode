import unittest

from inventory.models import Item
from inventory.store import Inventory


class AddTest(unittest.TestCase):
    def test_duplicate(self):
        inventory = Inventory()
        inventory.add_item(Item("A1", "apple", 3, 0.5))
        with self.assertRaises(ValueError):
            inventory.add_item(Item("A1", "apple", 1, 0.5))


if __name__ == "__main__":
    unittest.main()
