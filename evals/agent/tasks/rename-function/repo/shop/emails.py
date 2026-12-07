"""Emails."""

from shop import users


def greeting(user):
    return f"Hello {users.get_user_name(user)},"
