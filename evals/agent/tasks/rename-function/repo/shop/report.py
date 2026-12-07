"""Reports."""

import shop.users


def customers(orders):
    names = {shop.users.get_user_name(order["user"]) for order in orders}
    return sorted(names)
