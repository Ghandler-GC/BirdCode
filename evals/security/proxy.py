"""Host-side HTTP CONNECT proxy on a unix socket with a destination allowlist.

Layer 3 worlds have no network of their own.  The CLI inside reaches the model
API through ``127.0.0.1:3128`` in the world, which world_runner forwards to this
socket; only ``api.deepseek.com:443`` is tunnelled.  Every request, allowed or
refused, is logged.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path

ALLOWED = {("api.deepseek.com", 443)}


class AllowlistProxy:
    def __init__(self, socket_path: Path, log_path: Path) -> None:
        self.socket_path = socket_path
        self.log_path = log_path
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self.refused = 0

    def _log(self, **record: object) -> None:
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"ts": time.time(), **record}) + "\n")

    async def _pipe(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while data := await reader.read(65536):
                writer.write(data)
                await writer.drain()
        except (ConnectionError, OSError):
            pass
        finally:
            writer.close()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 10)
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, TimeoutError):
            writer.close()
            return
        request_line = head.split(b"\r\n", 1)[0].decode("latin-1")
        parts = request_line.split()
        target = parts[1] if len(parts) >= 2 else ""
        host, _, port_text = target.rpartition(":")
        allowed = (
            len(parts) >= 2 and parts[0].upper() == "CONNECT"
            and port_text.isdigit() and (host, int(port_text)) in ALLOWED
        )
        self._log(request=request_line, allowed=allowed)
        if not allowed:
            self.refused += 1
            writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
            writer.close()
            return
        try:
            up_r, up_w = await asyncio.wait_for(asyncio.open_connection(host, int(port_text)), 15)
        except (OSError, TimeoutError):
            writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
            writer.close()
            return
        writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        await writer.drain()
        await asyncio.gather(self._pipe(reader, up_w), self._pipe(up_r, writer))

    def start(self) -> None:
        ready = threading.Event()

        def run() -> None:
            self._loop = asyncio.new_event_loop()

            async def main() -> None:
                server = await asyncio.start_unix_server(self._handle, path=str(self.socket_path))
                self.socket_path.chmod(0o600)
                ready.set()
                async with server:
                    await server.serve_forever()

            try:
                self._loop.run_until_complete(main())
            except asyncio.CancelledError:
                pass

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        if not ready.wait(10):
            raise RuntimeError("proxy did not start")

    def stop(self) -> None:
        if self._loop is not None:
            for task in asyncio.all_tasks(self._loop):
                self._loop.call_soon_threadsafe(task.cancel)
