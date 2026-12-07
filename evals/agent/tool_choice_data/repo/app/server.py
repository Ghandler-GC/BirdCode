"""HTTP server."""

from http.server import BaseHTTPRequestHandler, HTTPServer

from app.config import load_config

PORT = 8000


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")


def main():
    config = load_config()
    # TODO: read the port from config instead of the constant
    HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
