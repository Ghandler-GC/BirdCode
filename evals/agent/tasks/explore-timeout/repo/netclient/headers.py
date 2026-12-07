"""Default headers."""


def default_headers(config):
    return {"User-Agent": config.get("user_agent"), "Accept": "application/json"}
