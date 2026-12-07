"""Restricted subprocess entry point for HTTP Hook requests."""

from __future__ import annotations

import json
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}
_MAX_TIMEOUT = 120
_MAX_RESPONSE = 64 * 1024


class _NoRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _execute(payload: object) -> dict[str, object]:
    if not isinstance(payload, dict):
        raise ValueError("payload must be an object")
    url = payload.get("url")
    method = payload.get("method")
    timeout = payload.get("timeout")
    response_limit = payload.get("response_limit")
    headers = payload.get("headers", {})
    body = payload.get("body")
    if not isinstance(url, str) or urlsplit(url).scheme.lower() not in {"http", "https"}:
        raise ValueError("only http/https URLs are allowed")
    if not isinstance(method, str) or method not in _METHODS:
        raise ValueError("HTTP method is not allowed")
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not 1 <= timeout <= _MAX_TIMEOUT:
        raise ValueError("timeout is out of range")
    if not isinstance(response_limit, int) or not 1 <= response_limit <= _MAX_RESPONSE:
        raise ValueError("response limit is out of range")
    if not isinstance(headers, dict) or not all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in headers.items()
    ):
        raise ValueError("headers must contain strings")
    if body is not None and not isinstance(body, str):
        raise ValueError("body must be a string")

    request = Request(
        url,
        data=body.encode() if body is not None else None,
        headers=headers,
        method=method,
    )
    try:
        opener = build_opener(_NoRedirectHandler())
        with opener.open(request, timeout=timeout) as response:
            raw = response.read(response_limit + 1)
            if len(raw) > response_limit:
                return {"output": "HTTP response exceeded size limit", "success": False}
            rendered = raw.decode(errors="replace")
            return {
                "output": f"HTTP {response.status}: {rendered}",
                "success": 200 <= response.status < 300,
            }
    except HTTPError as error:
        return {"output": f"HTTP error: {error.code}", "success": False}
    except URLError as error:
        return {"output": f"HTTP error: {error}", "success": False}


def main() -> int:
    if len(sys.argv) != 1:
        print("expected request JSON on stdin, without path arguments", file=sys.stderr)
        return 2
    try:
        payload = json.load(sys.stdin.buffer)
        print(json.dumps(_execute(payload)))
        return 0
    except Exception as error:
        print(f"invalid HTTP worker request: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
