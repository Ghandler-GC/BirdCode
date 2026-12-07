# inventory

`Inventory` keeps items by SKU. `Item` has `sku`, `name`, `qty` (int) and `price` (float).

## store.Inventory

- `add_item(item)`: already implemented. A duplicate SKU raises `ValueError`.
- `remove(sku, qty)`: take `qty` units out of stock.
  - `qty` must be a positive integer, otherwise `ValueError`.
  - An unknown SKU raises `KeyError`.
  - Removing more than is in stock raises `ValueError` and changes nothing.
  - An item whose stock reaches 0 stays in the inventory.
- `total_value()`: sum of `qty * price` over all items, rounded to 2 decimals.
- `low_stock(threshold)`: SKUs whose `qty` is below `threshold`, ordered by `qty`, then by SKU.
- `restock_plan(target)`: a dict from SKU to the number of units needed to reach `target`,
  only for items below `target`.

## csvio

- `to_csv(inventory)`: a string with the header `sku,name,qty,price` and one row per item,
  ordered by SKU. `price` always has 2 decimals. Lines end with `\n`, including the last one.
- `from_csv(text)`: the reverse. Blank lines are ignored. A row with the wrong number of fields,
  a non-integer `qty` or a non-number `price` raises `ValueError` whose message contains
  `line N`, where N is the 1-based line number in `text` (the header is line 1).
