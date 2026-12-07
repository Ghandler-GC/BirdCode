"""Users."""


def get_user_name(user):
    """The name shown to people: first and last name, or the login."""
    full = f"{user.get('first', '')} {user.get('last', '')}".strip()
    return full or user["login"]
