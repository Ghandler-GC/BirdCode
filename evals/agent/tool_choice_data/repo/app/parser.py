"""Parse note headers."""

from datetime import date


def parse_date(text):
    """Parse YYYY-MM-DD."""
    year, month, day = (int(part) for part in text.split("-"))
    return date(year, month, day)


def parse_tags(text):
    # TODO: allow quoted tags with spaces
    return [tag.strip() for tag in text.split(",") if tag.strip()]


def parse_header(lines):
    header = {}
    for line in lines:
        key, _, value = line.partition(":")
        header[key.strip().lower()] = value.strip()
    if "date" in header:
        header["date"] = parse_date(header["date"])
    if "tags" in header:
        header["tags"] = parse_tags(header["tags"])
    return header
