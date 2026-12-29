"""Answering: buffered and streamed asks through the agent run."""

import os
import re
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from filemem.errors import FileMemError
from filemem.harness.contracts import ModelRetry
from filemem.providers.retry import retry_stream
from filemem.claims.citations import validate_citations
from filemem.agent.limits import MAX_AGENT_LINEAGE_ITEMS
from filemem.app.support import SearchView


class AskUseCases:
    """Answering: buffered and streamed asks through the agent run."""

    def ask(
        self, question: str, session: str | None = None, trace: bool = False,
        trace_content: bool = False,
    ):
        if trace_content and not trace:
            raise FileMemError("Content tracing requires trace=true.", "invalid_tool", 2)
        self.acquire_run_slot()
        try:
            return self._ask(question, session, trace, trace_content)
        except FileMemError as exc:
            if not trace:
                exc.trace = None
            raise
        finally:
            self.run_slots.release()

    def _ask(self, question, session, trace=False, trace_content=False):
        for event in self._answer_events(
            question, session, trace_content=trace_content,
        ):
            if event["type"] == "final":
                if trace:
                    return {**event["result"], "trace": event.get("trace", [])}
                return event["result"]

    def stream_ask(self, question: str, session: str | None = None, trace: bool = False):
        self.acquire_run_slot()
        try:
            yield {
                "type": "progress",
                "message": "Starting answer; streamed text is an unvalidated draft.",
            }
            events = self._answer_events(question, session, draft=True)
            try:
                for event in events:
                    yield event if trace else {k: v for k, v in event.items() if k != "trace"}
            finally:
                events.close()
        finally:
            self.run_slots.release()

    def _answer_events(self, question, session, draft=False, trace_content=False):
        with self.lock:
            agent_mode = self.store.settings()["harness.strategy"] == "tool_calling"
            if not agent_mode and self.store.settings()["harness.claim_admissibility"] in {"strict", "evidence_review"}:
                mode = "Strict claim admissibility" if self.store.settings()["harness.claim_admissibility"] == "strict" else "Evidence review"
                raise FileMemError(mode + " requires tool_calling. Select it or explicitly choose citation_only compatibility mode.", "unsupported", 6)
            if (
                not agent_mode
                and session
                and self.store.db.execute(
                    "SELECT 1 FROM retained_sessions WHERE id=?", (session,)
                ).fetchone()
            ):
                raise FileMemError(
                    "Saved sessions require tool_calling mode; start a new chat for single_pass.",
                    "unsupported",
                    6,
                )
        if agent_mode:
            from filemem.agent.run import AgentRun
            from filemem.harness import ToolCallingStrategy

            yield from AgentRun(
                self, question, session, trace_content=trace_content,
            ).events(
                self.strategy or ToolCallingStrategy(), draft
            )
            return
        yield from self._single_pass_events(question, session, draft)

    def _single_pass_events(self, question, session, draft=False):
        run_id = uuid.uuid4().hex
        if session and not re.fullmatch(r"[a-f0-9]{32}", session):
            raise FileMemError("Session ID must be a 32-character hex identifier.")
        with self.lock:
            settings = self.store.settings()
            if not settings["models.answering.model"]:
                raise FileMemError(
                    "No answering model configured. Run filemem config; lexical search works without a model.",
                    "setup_required",
                    2,
                )
            revision = self.store.revision()
            previous = self.sessions.get(session, {}) if session else {}
            if previous.get("busy"):
                raise FileMemError("This session already has an active answer.")
            if session:
                self.make_room_for_session(session)
            history = previous.get("history", [])
            if previous.get("filesystem"):
                raise FileMemError(
                    "This session contains filesystem-tool history; use tool_calling or start a new chat.",
                    "unsupported",
                    6,
                )
            # Prior user wording assists simple follow-ups without a second model call.
            query = question
            if history:
                query = question + " " + history[-2]["content"][:500]
            trace = self.knowledge.retrieve_with_trace(
                query[:4000], 5, SearchView(self)
            )
            hits = list(trace.hits)
            if not question.strip() or len(question) > 4000:
                raise FileMemError("Question must be 1–4000 characters.")
            for hit in trace.lineage:
                self._validate_evidence(hit)
            memories = self.memories()
            if sum(len(m["text"]) for m in memories) > 12000:
                # Explicit bound, no unreported truncation of influential inputs.
                raise FileMemError(
                    "Active memories exceed the 12,000-character context budget; forget unused notes."
                )
            bundle = self.knowledge.assemble_context(question, hits, memories, history)
            # Conservative union: context policies cannot discard lineage.
            lineage = {
                item.id: item for item in [*previous.get("lineage", []), *trace.lineage]
            }
            if len(lineage) > MAX_AGENT_LINEAGE_ITEMS:
                raise FileMemError(
                    "Conversation evidence budget reached; start a new conversation."
                )
            for item in bundle.evidence:
                if item not in hits:
                    raise FileMemError(
                        "Context policy introduced unknown evidence.", "policy_error", 1
                    )
            if session:
                self.sessions[session] = {**previous, "busy": True, "run_id": run_id}

        def stamp(path):
            try:
                info = os.stat(path, follow_symlinks=False)
                return (
                    info.st_dev,
                    info.st_ino,
                    info.st_size,
                    info.st_mtime_ns,
                    info.st_ctime_ns,
                )
            except OSError:
                return None

        stamps = {item.id: stamp(item.path) for item in lineage.values()}

        def validate(rehash=True):
            if self.store.revision() != revision:
                raise FileMemError(
                    "State or permissions changed during this answer; final answer withheld. Any displayed draft is invalid.",
                    "state_changed",
                    4,
                )
            for item in lineage.values():
                if (
                    stamp(item.path) != stamps[item.id]
                    or not os.access(item.path, os.R_OK, effective_ids=True)
                    or not self._allowed(Path(item.path), self._source(item.source_id))
                ):
                    raise FileMemError(
                        "Evidence changed or access was revoked; draft discarded.",
                        "stale_evidence",
                        4,
                    )
                if rehash:
                    self._validate_evidence(item)

        @contextmanager
        def authorize_send():
            with self.lock:
                validate()
                self._authorize_disclosure(settings, lineage.values(), bool(memories))
                yield

        deadline = time.monotonic() + settings["harness.max_seconds"]
        attempts = 0

        def check_retry():
            with self.lock:
                validate(rehash=False)
            if time.monotonic() >= deadline:
                raise FileMemError("Answer time budget exhausted.", "budget_exhausted", 1)

        def attempt():
            nonlocal attempts
            check_retry()
            attempts += 1
            request_settings = {
                **settings,
                "_request_timeout": max(0.1, min(60, deadline - time.monotonic())),
            }
            from filemem.runs.action_costs import record_model_attempt
            with record_model_attempt(
                    self, run_id=run_id, model_step=attempts, settings=request_settings,
                    messages=bundle.messages, purpose="single_pass"):
                if draft:
                    provider_stream = self.gateway.stream(
                        request_settings, bundle.messages, authorize_send
                    )
                    try:
                        yield from provider_stream
                    finally:
                        provider_stream.close()
                else:
                    yield self.gateway.complete(request_settings, bundle.messages, authorize_send)

        try:
            pieces = []
            stream = retry_stream(
                attempt, check_retry,
                lambda delay: attempts < settings["harness.max_steps"]
                and deadline - time.monotonic() > delay,
            )
            try:
                for piece in stream:
                    if isinstance(piece, ModelRetry):
                        if piece.phase == "backoff":
                            pieces.clear()
                            yield {
                                "type": "draft_reset",
                                "message": "Retrying model request; unfinished draft cleared.",
                            }
                        yield piece.progress()
                        continue
                    check_retry()
                    if (
                        not isinstance(piece, str)
                        or sum(map(len, pieces)) + len(piece) > 32000
                    ):
                        raise FileMemError(
                            "Invalid or oversized model stream.", "provider_error", 1
                        )
                    if draft:
                        if not pieces:
                            yield {
                                "type": "evidence",
                                "items": [
                                    {"label": i, **asdict(item)}
                                    for i, item in enumerate(bundle.evidence, 1)
                                ],
                            }
                            # The generator may pause at the evidence event. A
                            # restriction committed in that interval wins too.
                            with self.lock:
                                validate(rehash=False)
                        yield {"type": "delta", "text": piece}
                    pieces.append(piece)
                answer = "".join(pieces)
                if not answer.strip():
                    raise FileMemError("Model stream returned no text.", "provider_error", 1)
            finally:
                stream.close()
            with self.lock:
                validate()
                cited = validate_citations(
                    answer, range(1, len(bundle.evidence) + 1), bool(bundle.evidence)
                )
                citations = [
                    {"label": i, **asdict(item)}
                    for i, item in enumerate(bundle.evidence, 1)
                    if i in cited
                ]
                result = {
                    "answer": answer,
                    "citations": citations,
                    "session": session,
                    "status": (
                        "completed" if bundle.evidence else "no_matching_evidence"
                    ),
                    "validation": "Each [n] points to a passage in your files. Whether that passage supports the sentence was not checked.",
                    "revision": revision,
                    "policies": self.knowledge.describe(),
                    "context": {
                        "selected_evidence": len(bundle.evidence),
                        "omitted_evidence": len(hits) - len(bundle.evidence),
                        "lineage_evidence": len(lineage),
                        "characters": sum(len(m["content"]) for m in bundle.messages),
                    },
                }
                if session:
                    self.sessions[session] = {
                        "history": (
                            history
                            + [
                                {"role": "user", "content": question},
                                {"role": "assistant", "content": answer[:8000]},
                            ]
                        )[-12:],
                        "lineage": list(lineage.values()),
                        "busy": False,
                        "last_activity": time.time(),
                    }
            yield {"type": "final", "result": result}
        finally:
            if session:
                with self.lock:
                    if self.sessions.get(session, {}).get("run_id") == run_id:
                        self.sessions[session]["busy"] = False
