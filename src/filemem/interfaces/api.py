import secrets
import json
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, validate_call

from filemem.errors import FileMemError
from filemem.runs.outcome import classify_failure


class RPC(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation: str
    args: dict[str, Any] = {}


class StreamRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: str = Field(min_length=1, max_length=4000)
    session: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    trace: bool = False


def create_api(application, owner_token: str, port: int = 8420):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    operations = {
        name: validate_call(getattr(application, name), config=ConfigDict(strict=True))
        for name in (
            "ping",
            "status",
            "config",
            "policies",
            "configure",
            "sources",
            "folders",
            "add",
            "remove",
            "source_rules",
            "exclude_source_path",
            "restore_source_path",
            "activate_source",
            "session_list",
            "session_show",
            "session_save",
            "session_close",
            "permissions",
            "deny",
            "check",
            "index",
            "schedule_index",
            "job_list",
            "job_show",
            "job_cancel",
            "recovery_show",
            "recovery_list",
            "recovery_resolve",
            "catalog",
            "read_document",
            "evidence_details",
            "timeline",
            "entities",
            "aggregate",
            "collect",
            "usage",
            "plan_escalation",
            "inspect_image",
            "search",
            "search_catalog",
            "remember",
            "memories",
            "memory_proposals",
            "reject_memory_proposal",
            "commit_memory_proposal",
            "forget",
            "privacy",
            "audio_privacy",
            "vision_privacy",
            "ask",
            "cancel_run",
            "agent_run_start",
            "agent_run_tool",
            "agent_run_finish",
            "agent_run_abort",
        )
    }

    @app.middleware("http")
    async def boundary(request: Request, call_next):
        allowed_hosts = {"filemem.local", f"127.0.0.1:{port}", f"localhost:{port}"}
        if (
            request.headers.get("host") not in allowed_hosts
            or "origin" in request.headers
        ):
            return JSONResponse(
                {"error": {"message": "Host/Origin rejected.", "exit_code": 4}},
                status_code=403,
            )
        if request.url.path == "/health" and request.method == "GET":
            return JSONResponse({"status": "ok"})
        supplied = request.headers.get("authorization", "")
        if not secrets.compare_digest(
            supplied.encode(), ("Bearer " + owner_token).encode()
        ):
            return JSONResponse(
                {"error": {"message": "Authentication required.", "exit_code": 4}},
                status_code=401,
            )
        try:
            size = int(request.headers.get("content-length", "-1"))
        except ValueError:
            size = -1
        if request.method == "POST" and (
            size < 0 or size > 65536 or "transfer-encoding" in request.headers
        ):
            return JSONResponse(
                {
                    "error": {
                        "message": "Provide a bounded Content-Length (maximum 64 KiB).",
                        "exit_code": 2,
                    }
                },
                status_code=413,
            )
        return await call_next(request)

    @app.exception_handler(Exception)
    async def unexpected_error(request, error):
        # An uncaught exception used to become a plain-text 500 that the
        # client misreported as an unreachable control socket. Answer in the
        # normal error envelope and keep the traceback in daemon.log only.
        import sys
        import traceback
        traceback.print_exception(type(error), error, error.__traceback__, file=sys.stderr)
        return JSONResponse(
            {
                "error": {
                    "code": "internal_error",
                    "message": f"Unexpected {type(error).__name__} in the FileMem daemon; see daemon.log.",
                    "exit_code": 1,
                    "failure_class": classify_failure("internal_error"),
                    "details": {"exception": type(error).__name__},
                }
            },
            status_code=500,
        )

    @app.exception_handler(FileMemError)
    async def filemem_error(request, error):
        return JSONResponse(
            {
                "error": {
                    "code": error.code,
                    "message": str(error),
                    "exit_code": error.exit_code,
                    "failure_class": classify_failure(error.code),
                    "permission_request": error.permission_request,
                    **({"details": error.details} if error.details is not None else {}),
                    **({"trace": error.trace} if error.trace is not None else {}),
                }
            },
            status_code=403 if error.exit_code == 4 else 400,
        )

    @app.get("/api/v1/ping")
    async def ping():
        # Stay off the synchronous RPC worker pool and application/catalog lock.
        return application.ping()

    @app.post("/api/v1/rpc")
    def dispatch(request: RPC):
        if request.operation == "shutdown":
            if request.args:
                raise FileMemError("Shutdown takes no arguments.")
            app.state.shutdown()
            return {"service": "stopping"}
        function = operations.get(request.operation)
        if function is None:
            raise FileMemError(
                "Unknown operation.", "unsupported", 6
            )
        try:
            result = function(**request.args)
            if request.operation == "evidence_details":
                return JSONResponse(result, headers={"Cache-Control": "no-store"})
            return result
        except ValidationError as exc:
            raise FileMemError("Invalid operation arguments. See filemem --help.") from exc

    @app.post("/api/v1/chat/stream")
    def stream_chat(request: StreamRequest):
        def events():
            stream = application.stream_ask(request.question, request.session, trace=True) if request.trace else application.stream_ask(request.question, request.session)
            try:
                for event in stream:
                    yield json.dumps(event, ensure_ascii=False) + "\n"
            except FileMemError as error:
                yield json.dumps(
                    {
                        "type": "error",
                        "message": str(error),
                        "code": error.code,
                        "failure_class": classify_failure(error.code),
                        "permission_request": error.permission_request,
                        **({"trace": error.trace} if request.trace and error.trace is not None else {}),
                    }
                ) + "\n"
            except Exception:
                yield json.dumps(
                    {
                        "type": "error",
                        "message": "Answer stream failed. Draft discarded; no automatic retry.",
                    }
                ) + "\n"
            finally:
                stream.close()

        return StreamingResponse(
            events(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    return app
