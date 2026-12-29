"""Owner-only browser gateway. Never opens an application database."""
import asyncio
import ipaddress
import json
import os
import re
import secrets
import threading
import webbrowser
from dataclasses import dataclass, field, replace
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import anyio
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from filemem.interfaces import daemon
from filemem.errors import FileMemError
from filemem.core.security import no_links

READS = frozenset("status config policies sources folders source_rules session_list session_show job_list job_show recovery_list recovery_show usage permissions evidence_details".split())
WRITES = frozenset("configure add remove schedule_index job_cancel session_save session_close recovery_resolve cancel_run".split())
ASSETS = Path(__file__).with_name("web_assets")
MAX_RESPONSE = 8 * 1024 * 1024


async def bounded_chunks(response, seconds=3660):
    """Bound total duration, not just idle time between network reads."""
    deadline = asyncio.get_running_loop().time() + seconds
    iterator = response.aiter_bytes().__aiter__()
    while True:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise TimeoutError("Gateway response deadline")
        try:
            chunk = await asyncio.wait_for(iterator.__anext__(), remaining)
        except StopAsyncIteration:
            return
        yield chunk


@dataclass(frozen=True)
class Connection:
    id: str
    label: str
    root: Path | None = None
    url: str | None = None
    token_env: str | None = None
    credential: str | None = field(default=None, repr=False)

    def client(self):
        if self.root is not None:
            if not no_links(self.root) or not (self.root / "control.sock").exists() or (self.root / "control.sock").is_symlink():
                raise ValueError("Local daemon unavailable")
            if self.root.stat().st_uid != os.getuid() or self.root.stat().st_mode & 0o077:
                raise ValueError("Unsafe state directory")
            credential = daemon.token(self.root)
            transport = httpx.AsyncHTTPTransport(uds=str(self.root / "control.sock"))
            url = "http://filemem.local"
        else:
            credential = self.credential or os.environ.get(self.token_env or "", "")
            transport, url = None, self.url
        if len(credential) < 32:
            raise ValueError("Missing daemon credential")
        return httpx.AsyncClient(base_url=url, transport=transport, trust_env=False,
                                follow_redirects=False, timeout=httpx.Timeout(3660, connect=10),
                                headers={"Authorization": "Bearer " + credential, "Accept-Encoding": "identity", "Host": "filemem.local"})


def connections(root: Path, registry: Path | None = None):
    if registry is None:
        return [Connection("local", "Local FileMem", root=root)]
    if registry.stat().st_size > 65536:
        raise ValueError("Connection registry exceeds 64 KiB")
    entries = json.loads(registry.read_text())
    return parse_connections(entries)


def parse_connections(entries):
    if not isinstance(entries, list) or not 1 <= len(entries) <= 16:
        raise ValueError("Provide 1–16 connections")
    result = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) - {"id", "label", "root", "url", "token_env"}:
            raise ValueError("Invalid connection entry")
        item = Connection(**entry)
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", item.id) or not isinstance(item.label, str) or not 1 <= len(item.label) <= 80:
            raise ValueError("Invalid connection identity")
        if item.id in {c.id for c in result}:
            raise ValueError("Duplicate connection ID")
        if item.root is not None:
            if item.url or item.token_env or not Path(item.root).is_absolute():
                raise ValueError("Local root must be absolute and exclusive")
            item = Connection(item.id, item.label, root=Path(item.root))
        else:
            if not isinstance(item.url, str) or not isinstance(item.token_env, str) or any(c.isspace() for c in item.url) or "\\" in item.url:
                raise ValueError("Invalid connection origin")
            url = urlsplit(item.url or "")
            _ = url.port  # Validate malformed and out-of-range ports at registration.
            loopback = False
            try:
                loopback = ipaddress.ip_address(url.hostname or "").is_loopback
            except ValueError:
                pass
            if (url.scheme not in {"http", "https"} or not url.hostname or
                (url.scheme == "http" and not loopback) or url.path or url.query or url.fragment or
                url.username or url.password or not item.token_env or
                not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", item.token_env)):
                raise ValueError("Use an HTTPS origin or literal loopback HTTP origin and token_env")
        result.append(item)
    return result


def failure(message, status=400):
    return JSONResponse({"error": {"message": message}}, status_code=status)


async def request_body(request):
    body = bytearray()
    async def read():
        async for chunk in request.stream():
            if len(body) + len(chunk) > 65536:
                raise ValueError("Request too large")
            body.extend(chunk)
    await asyncio.wait_for(read(), 10)
    return body


def create_web(items: list[Connection], token: str, authority: str, scheme="http", allow_insecure_http=False):
    if len(token) < 32:
        raise ValueError("Web token must contain at least 32 characters")
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    targets = {item.id: item for item in items}
    slots = asyncio.Semaphore(8)

    @app.middleware("http")
    async def boundary(request: Request, call_next):
        origin = request.headers.get("origin")
        if not allow_insecure_http and (request.headers.get("host") != authority or (origin is not None and origin != f"{scheme}://{authority}")):
            return failure("Host/Origin rejected", 403)
        if request.url.path.startswith("/api/") and not secrets.compare_digest(
            request.headers.get("authorization", "").encode(), ("Bearer " + token).encode()
        ):
            return failure("Web authentication required", 401)
        response = await call_next(request)
        response.headers.update({"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY",
            "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"})
        return response

    @app.get("/")
    async def index():
        return FileResponse(ASSETS / "index.html")

    @app.get("/assets/{name}")
    async def asset(name: str):
        if name not in {"app.js", "app.css", "app.js.LEGAL.txt", "icon.svg"} or not (ASSETS / name).is_file():
            return failure("Asset unavailable", 404)
        return FileResponse(ASSETS / name)

    @app.get("/api/connections")
    async def listing():
        return {"connections": [{"id": c.id, "label": c.label, "transport": "local socket" if c.root else "configured network"} for c in targets.values()]}

    @app.post("/api/connections")
    async def register(request: Request):
        try:
            body = await request_body(request)
        except (ValueError, TimeoutError):
            return failure("Request exceeds 64 KiB or body deadline", 413)
        try:
            data = json.loads(body)
            if not isinstance(data, dict) or set(data) - {"label", "root", "url", "token", "confirmed"}:
                raise ValueError()
            if data.pop("confirmed", False) is not True:
                return failure("Explicit connection confirmation required", 403)
            secret = data.pop("token", None)
            entry = {"id": secrets.token_hex(12), **data}
            if "root" in data:
                if secret is not None or "url" in data:
                    raise ValueError()
            else:
                if not isinstance(secret, str) or not re.fullmatch(r"[\x21-\x7e]{32,4096}", secret):
                    raise ValueError()
                # Shared registry validation; browser input cannot reference env secrets.
                entry["token_env"] = "RUNTIME_EXPLICIT_TOKEN"
            item = parse_connections([entry])[0]
            if secret is not None:
                item = replace(item, token_env=None, credential=secret)
        except (ValueError, TypeError):
            return failure("Provide a label and absolute state root, or an HTTPS/loopback-HTTP origin with a daemon token (32–4096 printable characters).")
        # No await between checking and registering: atomic in this gateway event loop.
        if len(targets) >= 16:
            return failure("Connection limit reached (16).", 409)
        if any((item.root is not None and item.root == c.root) or
               (item.url is not None and item.url == c.url) for c in targets.values()):
            return failure("This destination is already registered.", 409)
        targets[item.id] = item
        return {"connection": {"id": item.id, "label": item.label,
                "transport": "local socket" if item.root else "configured network"},
                "retention": "web_process_only"}

    @app.post("/api/{connection}/{mode}")
    async def proxy(connection: str, mode: str, request: Request):
        if connection not in targets or mode not in {"rpc", "stream"}:
            return failure("Unknown connection or route", 404)
        try:
            body = await request_body(request)
        except (ValueError, TimeoutError):
            return failure("Request exceeds 64 KiB or body deadline", 413)
        try:
            data = json.loads(body)
            if not isinstance(data, dict):
                raise ValueError()
            if mode == "rpc":
                if set(data) - {"operation", "args", "confirmed"}:
                    raise ValueError()
                op = data.get("operation")
                if op not in READS | WRITES | {"ask"}:
                    return failure("Operation unavailable in web interface", 403)
                if op in WRITES and data.pop("confirmed", False) is not True:
                    return failure("Explicit confirmation required", 403)
                data.pop("confirmed", None)
                if not isinstance(data.get("args", {}), dict):
                    raise ValueError()
                # Never hold a browser connection for synchronous ingestion.
                if op == "add":
                    data.setdefault("args", {})["wait"] = False
            elif set(data) - {"question", "session", "trace"}:
                raise ValueError()
        except (ValueError, TypeError):
            return failure("Invalid request")
        try:
            await asyncio.wait_for(slots.acquire(), timeout=0.1)
        except TimeoutError:
            return failure("Web gateway busy; try later", 429)
        client = upstream = None
        handed_off = False
        async def cleanup():
            try:
                with anyio.move_on_after(5, shield=True):
                    if upstream is not None:
                        await upstream.aclose()
                    if client is not None:
                        await client.aclose()
            finally:
                slots.release()
        try:
            client = targets[connection].client()
            path = "/api/v1/chat/stream" if mode == "stream" else "/api/v1/rpc"
            seconds = 3660 if mode == "stream" or data.get("operation") in {"ask", "recovery_resolve"} else 130
            upstream = await asyncio.wait_for(client.send(client.build_request("POST", path, json=data), stream=True), seconds)
            if upstream.is_redirect:
                raise ValueError("Redirect refused")
            if upstream.headers.get("content-encoding", "identity").lower() != "identity":
                raise ValueError("Compressed upstream responses are not accepted")
            if upstream.status_code == 401:
                return failure("Selected daemon rejected its credential. Check the daemon owner token; your web login is separate.", 502)
            if mode != "stream" or upstream.status_code != 200:
                content = bytearray()
                async for chunk in bounded_chunks(upstream, seconds):
                    content.extend(chunk)
                    if len(content) > MAX_RESPONSE:
                        raise ValueError("Response too large")
                # Require JSON; never expose proxy HTML/error pages.
                parsed = json.loads(content)
                return JSONResponse(parsed, status_code=upstream.status_code)
            async def events():
                total = 0
                try:
                    async for chunk in bounded_chunks(upstream):
                        total += len(chunk)
                        if total > MAX_RESPONSE:
                            raise ValueError("Stream limit")
                        yield chunk
                except (httpx.HTTPError, ValueError, TimeoutError):
                    yield b'\n{"type":"error","message":"Gateway stream interrupted. Draft discarded; execution may continue. No automatic retry."}\n'
                finally:
                    await cleanup()
            handed_off = True
            return StreamingResponse(events(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no"})
        except (httpx.HTTPError, ValueError, OSError, FileMemError, TimeoutError):
            return failure("Daemon unavailable or invalid response. Check the daemon and connection settings. No automatic retry; execution may continue.", 502)
        finally:
            if not handed_off:
                await cleanup()
    return app


def serve(root, host="127.0.0.1", port=8080, registry=None, public_host=None, certfile=None, keyfile=None,
          allow_insecure_http=False, open_browser=True):
    import uvicorn
    try:
        loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if not loopback and not (certfile and keyfile) and not allow_insecure_http:
        raise FileMemError("Non-loopback web binding requires --ssl-certfile and --ssl-keyfile, or explicit --allow-insecure-http (plaintext token and data).")
    if bool(certfile) != bool(keyfile):
        raise FileMemError("Provide both TLS certificate and key.")
    name = public_host or host
    if name in {"0.0.0.0", "::"} and allow_insecure_http:
        name = "localhost"  # Display URL only; insecure mode accepts every host.
    if name in {"0.0.0.0", "::"} or not re.fullmatch(r"[a-zA-Z0-9.:-]+", name):
        raise FileMemError("Wildcard binding requires a concrete --public-host.")
    authority = f"[{name}]:{port}" if ":" in name else f"{name}:{port}"
    token = os.environ.get("FILEMEM_WEB_TOKEN") or secrets.token_urlsafe(32)
    try:
        app = create_web(connections(root, registry), token, authority, "https" if certfile else "http", allow_insecure_http=allow_insecure_http)
    except (ValueError, TypeError) as exc:
        raise FileMemError("Invalid web connection registry or token configuration.") from exc
    if not (ASSETS / "app.js").is_file():
        raise FileMemError("Web assets missing. Run npm install and npm run build in web/.")
    if allow_insecure_http:
        print("WARNING: Insecure HTTP enabled. All Host/Origin values are accepted; browser/network protections are weakened. Without TLS, the web owner token, chat and workspace data can be intercepted or modified. Token authentication is still required. Use only on a trusted, isolated network; never expose this listener to the public internet.")
    address = f"{'https' if certfile else 'http'}://{authority}/"
    if os.environ.get("FILEMEM_WEB_TOKEN"):
        print(f"FileMem web: {address} (sign in with FILEMEM_WEB_TOKEN)", flush=True)
    else:
        # The part after # stays in the browser: it is never sent to the server or logged.
        link = f"{address}#token={token}"
        print(f"FileMem web: {link}\nOpen this link; it signs you in. Keep it private.", flush=True)
        if open_browser and loopback and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            threading.Timer(1, webbrowser.open, (link,)).start()
    uvicorn.run(app, host=host, port=port, ssl_certfile=certfile, ssl_keyfile=keyfile,
                proxy_headers=False, access_log=False, limit_concurrency=32, timeout_keep_alive=5)
