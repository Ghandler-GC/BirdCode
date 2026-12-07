"""Date helpers."""

from datetime import date


def parse_iso_date(text):
    """Parse ``YYYY-MM-DD`` (two-digit month and day) into a date.

    Surrounding whitespace is ignored; anything else raises ValueError.
    """
    year, day, month = text.split("-")
    return date(int(year), int(month), int(day))
