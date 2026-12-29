"""One deadline for MinerU discovery, layout and block HTTP operations.

The optional client's async HTTP factory is the only version-sensitive seam.
No synchronous extraction fallback or provider retry is permitted.
"""
import asyncio
import math
import time


def _guarded_transport(transport):
    """True only for httpcore-backed transports with write-boundary traces.

    mineru-vl-utils wraps the HTTPX transport in httpx_retries.RetryTransport.
    Accept that wrapper only when it cannot replay (total=0) and its async
    inner transport is httpx.AsyncHTTPTransport; the inner transport keeps
    the same destination and proxy/env behaviour as before.
    """
    import httpx
    if isinstance(transport, httpx.AsyncHTTPTransport):
        return True
    try:
        from httpx_retries import RetryTransport
    except ImportError:
        return False
    if type(transport) is not RetryTransport:
        return False
    retry = getattr(transport, "retry", None)
    inner = getattr(transport, "_async_transport", None)
    return getattr(retry, "total", None) == 0 and isinstance(inner, httpx.AsyncHTTPTransport)


def failure_details(exc):
    """Bounded, content-free classification of a MinerU failure for diagnostics.

    The adapter deliberately withholds provider text, so failures were
    indistinguishable. Report only exception class names (outermost first), a
    coarse kind and an HTTP status when one exists; never messages or bodies.
    """
    chain, status, seen = [], None, set()
    cur = exc
    while cur is not None and id(cur) not in seen and len(chain) < 6:
        seen.add(id(cur))
        chain.append(type(cur).__name__[:60])
        value = getattr(cur, "status_code", None)
        if status is None and isinstance(value, int) and 100 <= value <= 599:
            status = value
        cur = cur.__cause__ or cur.__context__
    names = set(chain)
    text = " ".join(str(c) for c in (exc, exc.__cause__) if c is not None).lower()
    if status is not None or "HttpResponseError" in names:
        kind = "http_status"
    elif "truncated" in text:
        kind = "truncated"
    elif names & {"ReadTimeout", "WriteTimeout", "PoolTimeout", "ConnectTimeout"}:
        kind = "http_timeout"
    elif names & {"ConnectError", "ReadError", "RemoteProtocolError", "WriteError"}:
        kind = "transport"
    elif "guard" in text or "replay" in text:
        kind = "guard"
    elif names & {"ServerError", "RequestError"}:
        kind = "server_response"
    else:
        kind = "other"
    details = {"failure_kind": "mineru_" + kind, "exception_chain": chain}
    if status is not None:
        details["http_status"] = status
    return details


def extract(image, *, server_url, model_name=None, headers=None, timeout,
            check=lambda: None, authorize_send=None, max_concurrency=100):
    if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("MinerU deadline must be finite and positive")
    end = time.monotonic() + timeout
    def current():
        check()
        if time.monotonic() >= end:
            raise TimeoutError("MinerU operation deadline reached")

    from mineru_vl_utils import MinerUClient

    current()
    # Suppress constructor network I/O. Optional model discovery is performed
    # below, inside the same cancellable allowance as extraction.
    client = MinerUClient(
        backend="http-client", server_url=server_url,
        model_name=model_name or "pending-model-discovery", server_headers=headers,
        skip_model_name_checking=True, http_timeout=timeout,
        connect_timeout=min(10, timeout), max_retries=0, use_tqdm=False,
        max_concurrency=max_concurrency,
    )
    vlm = client.client
    original_factory = vlm._new_aio_client

    async def new_http_client():
        http = await original_factory()
        original_send = http.send

        async def guarded_send(request, *args, **kwargs):
            if authorize_send is None:
                return await original_send(request, *args, **kwargs)
            # Only HTTPX's HTTPcore transport supplies the write-boundary trace
            # used below. Unknown/custom transports fail BEFORE sending bytes.
            if not _guarded_transport(http._transport_for_url(request.url)):
                raise ValueError("MinerU transport lacks guarded write boundaries")
            guard = None
            entered = False
            previous_trace = request.extensions.get("trace")

            async def trace(event, info):
                nonlocal guard, entered
                if event.endswith("send_request_headers.started"):
                    if entered:
                        raise ValueError("MinerU attempted an implicit request replay")
                    current()
                    candidate = authorize_send(request.method == "POST")
                    candidate.__enter__()
                    guard, entered = candidate, True
                    current()
                elif event.endswith(("send_request_body.complete", "send_request_body.failed",
                                     "send_request_headers.failed")) and guard is not None:
                    active, guard = guard, None
                    active.__exit__(None, None, None)
                if previous_trace is not None:
                    await previous_trace(event, info)

            request.extensions["trace"] = trace
            try:
                response = await original_send(request, *args, **kwargs)
                if not entered or guard is not None:
                    raise ValueError("MinerU transport did not complete guarded request writes")
                current()
                return response
            finally:
                if guard is not None:
                    guard.__exit__(None, None, None)
                if previous_trace is None:
                    request.extensions.pop("trace", None)
                else:
                    request.extensions["trace"] = previous_trace

        http.send = guarded_send

        async def before_request(request):
            current()
            remaining = end - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("MinerU operation deadline reached")
            if str(request.url) not in {vlm.models_url, vlm.chat_url}:
                raise ValueError("Unexpected MinerU request destination")
            request.extensions["timeout"] = {
                "connect": min(10, remaining), "read": remaining,
                "write": remaining, "pool": remaining,
            }

        http.event_hooks["request"].append(before_request)
        return http

    vlm._new_aio_client = new_http_client

    async def work():
        try:
            if not model_name:
                http = await vlm._aio_client()
                response = await http.get(vlm.models_url)
                if response.status_code != 200:
                    raise ValueError("MinerU model discovery failed")
                models = response.json().get("data", [])
                if not models or not isinstance(models[0].get("id"), str) or not models[0]["id"]:
                    raise ValueError("MinerU model discovery returned no model")
                vlm.model_name = models[0]["id"]
            current()
            result = await client.aio_two_step_extract(image)
            current()
            return result
        finally:
            await client.aclose()

    async def bounded():
        return await asyncio.wait_for(work(), timeout=max(.001, end - time.monotonic()))

    try:
        return asyncio.run(bounded())
    except asyncio.TimeoutError as exc:
        raise TimeoutError("MinerU operation deadline reached") from exc
