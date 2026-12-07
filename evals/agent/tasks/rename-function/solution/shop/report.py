"""Reports."""

import shop.users


def customers(orders):
    names = {shop.users.display_name(order["user"]) for order in orders}
    return sorted(names)
