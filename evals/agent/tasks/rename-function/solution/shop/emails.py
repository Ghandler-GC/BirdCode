"""Emails."""

from shop import users


def greeting(user):
    return f"Hello {users.display_name(user)},"
