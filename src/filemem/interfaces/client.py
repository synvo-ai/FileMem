"""Persistent owner control client. No daemon probes on the per-message path."""

from pathlib import Path
import json

import httpx

from filemem.interfaces import daemon
from filemem.errors import FileMemError


class OwnerClient:
    def __init__(self, root: Path):
        self.root = root
        self.http: httpx.Client | None = None

    def connect(self) -> dict:
        self.close()
        daemon.start(self.root)
        daemon.prepare(self.root)
        if (self.root / "control.sock").is_symlink():
            raise FileMemError(
                "Unexpected control socket symlink.", "permission_denied", 4
            )
        self.http = httpx.Client(
            transport=httpx.HTTPTransport(uds=str(self.root / "control.sock")),
            base_url="http://filemem.local",
            timeout=httpx.Timeout(130, connect=3),
            trust_env=False,
            headers={"Authorization": "Bearer " + daemon.token(self.root)},
        )
        # The start-up reply only says that the service is ready.
        return {
            "status": self.request("status"),
            "config": self.request("config"),
            "privacy": self.request("privacy"),
        }

    def request(self, operation: str, **args):
        if self.http is None:
            raise FileMemError("Disconnected. Use /reconnect.", "service_unavailable", 3)
        try:
            response = self.http.post(
                "/api/v1/rpc", json={"operation": operation, "args": args}
            )
            payload = response.json()
        except (httpx.HTTPError, ValueError, OSError) as exc:
            # A failed request may already have reached the daemon. Never replay it.
            raise FileMemError(
                "Request could not complete. Use /reconnect; the previous operation may still be running and was not retried.",
                "service_unavailable",
                3,
            ) from exc
        if response.is_error:
            error = payload.get("error", {}) if isinstance(payload, dict) else {}
            raise FileMemError(
                error.get("message", "Request rejected."),
                error.get("code", "request_error"),
                error.get("exit_code", 1),
                permission_request=error.get("permission_request"),
            )
        return payload

    def snapshot(self) -> dict:
        return {
            "status": self.request("status"),
            "config": self.request("config"),
            "privacy": self.request("privacy"),
        }

    def stream(self, question: str, session: str | None = None):
        if self.http is None:
            raise FileMemError("Disconnected. Use /reconnect.", "service_unavailable", 3)
        try:
            with self.http.stream(
                "POST",
                "/api/v1/chat/stream",
                json={"question": question, "session": session},
                timeout=httpx.Timeout(3660, connect=3),
            ) as response:
                if response.status_code == 404:
                    raise FileMemError(
                        "Daemon lacks streaming support. Exit and run uv run filemem restart after upgrading.",
                        "unsupported",
                        6,
                    )
                if response.is_error:
                    raise FileMemError(
                        f"Chat stream rejected (HTTP {response.status_code}). No automatic retry.",
                        "request_error",
                        1,
                    )
                for line in response.iter_lines():
                    if not line:
                        continue
                    if len(line) > 1024 * 1024:
                        raise FileMemError("Oversized chat stream event.")
                    event = json.loads(line)
                    if event.get("type") == "error":
                        raise FileMemError(
                            event.get("message", "Stream failed."),
                            event.get("code", "stream_error"),
                            1,
                            permission_request=event.get("permission_request"),
                        )
                    yield event
                    if event.get("type") == "final":
                        return
                raise FileMemError(
                    "Chat stream disconnected before final validation. Draft discarded; no automatic retry.",
                    "service_unavailable",
                    3,
                )
        except (httpx.HTTPError, ValueError, OSError) as exc:
            raise FileMemError(
                "Chat stream interrupted. Draft discarded; server/provider may still be running. No request was retried.",
                "service_unavailable",
                3,
            ) from exc

    def close(self):
        if self.http is not None:
            self.http.close()
            self.http = None
