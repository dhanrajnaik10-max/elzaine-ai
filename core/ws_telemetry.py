"""
Elzaine AI v0.0.4 — Zero-Dependency 1 Hz WebSocket Telemetry Server
====================================================================
Lightweight RFC 6455 WebSocket broadcaster bound strictly to 127.0.0.1.
Uses Python stdlib asyncio (<1 MB RAM overhead vs ~50 MB for FastAPI/uvicorn).
"""

import asyncio
import base64
import hashlib
import json
import logging
import socket
import struct
import threading
from typing import Any, Callable, Optional, Set

logger = logging.getLogger("elzaine.ws")

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def _encode_text_frame(payload: str) -> bytes:
    """Encodes a server-to-client unmasked RFC 6455 text frame."""
    data = payload.encode("utf-8")
    length = len(data)
    if length < 126:
        header = struct.pack("!BB", 0x81, length)
    elif length < 65536:
        header = struct.pack("!BBH", 0x81, 126, length)
    else:
        header = struct.pack("!BBQ", 0x81, 127, length)
    return header + data


class WebSocketTelemetryServer:
    """Streams JSON telemetry snapshots at 1 Hz over ws://127.0.0.1:<port>/ws."""

    def __init__(
        self,
        snapshot_fn: Callable[[], dict[str, Any]],
        host: str = "127.0.0.1",
        port: int = 18765,
        interval_sec: float = 1.0,
    ) -> None:
        self._snapshot_fn = snapshot_fn
        self._host = host
        self._requested_port = port
        self.port: int = port
        self._interval = max(0.5, float(interval_sec))
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._clients: Set[asyncio.StreamWriter] = set()

    @property
    def url(self) -> str:
        return f"ws://{self._host}:{self.port}/ws"

    def start(self) -> str:
        if self._thread and self._thread.is_alive():
            return self.url
        self._stop_event.clear()
        ready = threading.Event()

        def _runner() -> None:
            loop = asyncio.new_event_loop()
            self._loop = loop
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(self._serve(ready))
            except Exception as err:
                logger.warning("Telemetry WS stopped: %s", err)
                ready.set()
            finally:
                try:
                    pending = asyncio.all_tasks(loop)
                    for t in pending:
                        t.cancel()
                    if pending:
                        loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                except Exception:
                    pass
                loop.close()

        self._thread = threading.Thread(target=_runner, name="elzaine-ws-telemetry", daemon=True)
        self._thread.start()
        ready.wait(timeout=2.0)
        return self.url

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        self._clients.clear()

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            raw_hdr = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=3.0)
        except Exception:
            writer.close()
            return

        header_text = raw_hdr.decode("latin-1", errors="ignore")
        ws_key = ""
        for line in header_text.split("\r\n"):
            if line.lower().startswith("sec-websocket-key:"):
                ws_key = line.split(":", 1)[1].strip()
                break

        if not ws_key:
            # Simple HTTP health/snapshot fallback
            snap = json.dumps(self._snapshot_fn())
            resp = (
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(snap.encode('utf-8'))}\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n"
                + snap
            )
            writer.write(resp.encode("utf-8"))
            await writer.drain()
            writer.close()
            return

        accept = base64.b64encode(
            hashlib.sha1((ws_key + _WS_GUID).encode("ascii")).digest()
        ).decode("ascii")
        handshake = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
        )
        writer.write(handshake.encode("ascii"))
        await writer.drain()
        self._clients.add(writer)

        # Send immediate snapshot so UI paints instantaneously
        try:
            writer.write(_encode_text_frame(json.dumps(self._snapshot_fn())))
            await writer.drain()
            # Keep socket alive waiting for client close frame
            while not self._stop_event.is_set():
                try:
                    data = await asyncio.wait_for(reader.read(128), timeout=1.0)
                    if not data:
                        break
                    # Check WebSocket close opcode (0x08)
                    if (data[0] & 0x0F) == 0x08:
                        break
                except asyncio.TimeoutError:
                    continue
        except Exception:
            pass
        finally:
            self._clients.discard(writer)
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def _broadcast_loop(self) -> None:
        while not self._stop_event.is_set():
            await asyncio.sleep(self._interval)
            if not self._clients:
                continue
            try:
                frame = _encode_text_frame(json.dumps(self._snapshot_fn()))
            except Exception as err:
                logger.debug("Telemetry snapshot error: %s", err)
                continue
            stale: list[asyncio.StreamWriter] = []
            for writer in list(self._clients):
                try:
                    writer.write(frame)
                    await writer.drain()
                except Exception:
                    stale.append(writer)
            for w in stale:
                self._clients.discard(w)
                try:
                    w.close()
                except Exception:
                    pass

    async def _serve(self, ready: threading.Event) -> None:
        bind_port = self._requested_port
        server = None
        for candidate in (bind_port, 0):
            try:
                server = await asyncio.start_server(
                    self._handle_client,
                    self._host,
                    candidate,
                    reuse_address=True,
                )
                break
            except OSError:
                continue
        if server is None:
            ready.set()
            return

        sock = server.sockets[0]
        self.port = int(sock.getsockname()[1])
        logger.info("1 Hz WebSocket telemetry live at %s", self.url)
        ready.set()

        broadcaster = asyncio.create_task(self._broadcast_loop())
        try:
            while not self._stop_event.is_set():
                await asyncio.sleep(0.25)
        finally:
            broadcaster.cancel()
            server.close()
            try:
                await server.wait_closed()
            except Exception:
                pass
