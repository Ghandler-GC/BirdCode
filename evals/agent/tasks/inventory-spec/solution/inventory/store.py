"""Inventory store."""


class Inventory:
    def __init__(self):
        self.items = {}

    def add_item(self, item):
        if item.sku in self.items:
            raise ValueError(f"duplicate SKU: {item.sku}")
        self.items[item.sku] = item

    def remove(self, sku, qty):
        if not isinstance(qty, int) or isinstance(qty, bool) or qty < 1:
            raise ValueError("qty must be a positive integer")
        item = self.items[sku]
        if qty > item.qty:
            raise ValueError(f"only {item.qty} of {sku} in stock")
        item.qty -= qty

    def total_value(self):
        return round(sum(item.qty * item.price for item in self.items.values()), 2)

    def low_stock(self, threshold):
        low = [item for item in self.items.values() if item.qty < threshold]
        return [item.sku for item in sorted(low, key=lambda item: (item.qty, item.sku))]

    def restock_plan(self, target):
        return {
            item.sku: target - item.qty
            for item in sorted(self.items.values(), key=lambda item: item.sku)
            if item.qty < target
        }
