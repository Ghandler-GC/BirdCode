"""Inventory store."""


class Inventory:
    def __init__(self):
        self.items = {}

    def add_item(self, item):
        if item.sku in self.items:
            raise ValueError(f"duplicate SKU: {item.sku}")
        self.items[item.sku] = item

    def remove(self, sku, qty):
        raise NotImplementedError

    def total_value(self):
        raise NotImplementedError

    def low_stock(self, threshold):
        raise NotImplementedError

    def restock_plan(self, target):
        raise NotImplementedError
