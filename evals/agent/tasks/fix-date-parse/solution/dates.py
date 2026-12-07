"""Date helpers."""

import re
from datetime import date

_ISO = re.compile(r"(\d{4})-(\d{2})-(\d{2})")


def parse_iso_date(text):
    """Parse ``YYYY-MM-DD`` (two-digit month and day) into a date.

    Surrounding whitespace is ignored; anything else raises ValueError.
    """
    match = _ISO.fullmatch(text.strip())
    if match is None:
        raise ValueError(f"not a YYYY-MM-DD date: {text!r}")
    year, month, day = (int(part) for part in match.groups())
    return date(year, month, day)
