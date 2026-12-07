import unittest

from inventory.csvio import from_csv, to_csv
from inventory.models import Item
from inventory.store import Inventory


def sample():
    inventory = Inventory()
    for item in (
        Item("B2", "bread", 2, 2.25),
        Item("A1", "apple", 10, 0.5),
        Item("C3", "cheese", 2, 7.1),
        Item("D4", "dates", 0, 3.0),
    ):
        inventory.add_item(item)
    return inventory


class StoreTest(unittest.TestCase):
    def test_remove(self):
        inventory = sample()
        inventory.remove("A1", 4)
        self.assertEqual(inventory.items["A1"].qty, 6)
        inventory.remove("B2", 2)
        self.assertEqual(inventory.items["B2"].qty, 0)

    def test_remove_errors(self):
        inventory = sample()
        with self.assertRaises(KeyError):
            inventory.remove("ZZ", 1)
        for qty in (0, -1):
            with self.assertRaises(ValueError):
                inventory.remove("A1", qty)
        with self.assertRaises(ValueError):
            inventory.remove("A1", 11)
        self.assertEqual(inventory.items["A1"].qty, 10)

    def test_total_value(self):
        self.assertEqual(sample().total_value(), 23.7)

    def test_low_stock(self):
        self.assertEqual(sample().low_stock(3), ["D4", "B2", "C3"])
        self.assertEqual(sample().low_stock(0), [])

    def test_restock_plan(self):
        self.assertEqual(sample().restock_plan(5), {"B2": 3, "C3": 3, "D4": 5})


class CsvTest(unittest.TestCase):
    def test_to_csv(self):
        self.assertEqual(
            to_csv(sample()),
            "sku,name,qty,price\n"
            "A1,apple,10,0.50\n"
            "B2,bread,2,2.25\n"
            "C3,cheese,2,7.10\n"
            "D4,dates,0,3.00\n",
        )

    def test_round_trip(self):
        restored = from_csv(to_csv(sample()))
        self.assertEqual(sorted(restored.items), ["A1", "B2", "C3", "D4"])
        self.assertEqual(restored.items["C3"].price, 7.1)
        self.assertEqual(restored.items["A1"].qty, 10)

    def test_blank_lines(self):
        restored = from_csv("sku,name,qty,price\n\nA1,apple,1,1.00\n\n")
        self.assertEqual(list(restored.items), ["A1"])

    def test_bad_rows_name_the_line(self):
        for text, line in (
            ("sku,name,qty,price\nA1,apple,x,1.0\n", 2),
            ("sku,name,qty,price\nA1,apple,1,1.0\nB2,bread,1\n", 3),
            ("sku,name,qty,price\nA1,apple,1,cheap\n", 2),
        ):
            with self.subTest(line=line):
                with self.assertRaises(ValueError) as caught:
                    from_csv(text)
                self.assertIn(f"line {line}", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
