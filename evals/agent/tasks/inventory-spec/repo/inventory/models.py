"""Data types."""

from dataclasses import dataclass


@dataclass
class Item:
    sku: str
    name: str
    qty: int
    price: float
