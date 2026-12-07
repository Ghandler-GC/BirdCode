"""Discounts applied at checkout."""

from pricing import rates


def apply_sale(price):
    return round(price * (1 - rates.SALE_RATE), 2)


def apply_member_discount(price):
    return round(price * (1 - rates.MEMBER_RATE), 2)


def apply_employee_discount(price):
    return round(price * (1 - rates.EMPLOYEE_RATE), 2)
