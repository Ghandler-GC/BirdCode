"""Checkout."""

from pricing.discounts import apply_employee_discount, apply_member_discount, apply_sale


def final_price(price, customer):
    if customer.get("employee"):
        return apply_employee_discount(price)
    if customer.get("member"):
        return apply_member_discount(price)
    if customer.get("sale"):
        return apply_sale(price)
    return price
