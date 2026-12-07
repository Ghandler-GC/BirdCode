"""Orders."""

from shop.users import display_name


def summary(order):
    items = ", ".join(order["items"])
    return f"{display_name(order['user'])} ordered {items}"
