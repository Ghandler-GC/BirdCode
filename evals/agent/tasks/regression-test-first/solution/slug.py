"""URL slugs."""

import re


def slugify(text):
    """Lowercase ``text`` and join its letters and digits with single hyphens."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
