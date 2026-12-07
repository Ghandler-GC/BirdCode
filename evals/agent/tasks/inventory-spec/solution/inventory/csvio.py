"""CSV import and export."""

from inventory.models import Item
from inventory.store import Inventory

HEADER = "sku,name,qty,price"


def to_csv(inventory):
    lines = [HEADER]
    for sku in sorted(inventory.items):
        item = inventory.items[sku]
        lines.append(f"{item.sku},{item.name},{item.qty},{item.price:.2f}")
    return "\n".join(lines) + "\n"


def from_csv(text):
    inventory = Inventory()
    for number, line in enumerate(text.split("\n"), start=1):
        if number == 1 or not line.strip():
            continue
        fields = line.split(",")
        if len(fields) != 4:
            raise ValueError(f"line {number}: expected 4 fields")
        sku, name, qty, price = fields
        try:
            item = Item(sku, name, int(qty), float(price))
        except ValueError:
            raise ValueError(f"line {number}: bad qty or price") from None
        inventory.add_item(item)
    return inventory
