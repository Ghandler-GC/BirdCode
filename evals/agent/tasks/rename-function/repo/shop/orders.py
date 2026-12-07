"""Orders."""

from shop.users import get_user_name


def summary(order):
    items = ", ".join(order["items"])
    return f"{get_user_name(order['user'])} ordered {items}"
