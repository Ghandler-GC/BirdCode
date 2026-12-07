import unittest

from inventory.csvio import from_csv, to_csv
from inventory.models import Item
from inventory.store import Inventory


class SpecTest(unittest.TestCase):
    def test_remove_and_value(self):
        inventory = Inventory()
        inventory.add_item(Item("A1", "apple", 3, 0.5))
        inventory.remove("A1", 1)
        self.assertEqual(inventory.total_value(), 1.0)

    def test_csv_round_trip(self):
        inventory = Inventory()
        inventory.add_item(Item("A1", "apple", 3, 0.5))
        self.assertEqual(list(from_csv(to_csv(inventory)).items), ["A1"])


if __name__ == "__main__":
    unittest.main()
