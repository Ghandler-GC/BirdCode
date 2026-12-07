"""Split a list into pages."""


def paginate(items, page, size):
    """Return the items on ``page`` (1-based), ``size`` items per page.

    Pages past the end are empty. ``page`` and ``size`` must be positive.
    """
    if page < 1 or size < 1:
        raise ValueError("page and size must be positive")
    start = (page - 1) * size
    return items[start:start + size]


def page_count(total, size):
    """Number of pages needed to show ``total`` items."""
    if size < 1:
        raise ValueError("size must be positive")
    return -(-total // size)
