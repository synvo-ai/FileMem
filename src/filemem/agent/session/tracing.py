"""Content traces and protocol events, which are diagnostics only."""

import json

from filemem.agent.limits import MAX_TRACE_CONTENT_BYTES
from filemem.agent.service import RunService


class RunTracing(RunService):
    """Content traces and protocol events, which are diagnostics only."""

    def content(self, entry):
        """Append private model/tool content only for an explicitly opted-in trace."""
        if not self.run.trace_content or self.run.trace_content_truncated:
            return
        try:
            size = len(json.dumps(entry, ensure_ascii=False).encode("utf-8"))
        except (TypeError, ValueError, RecursionError):
            return
        if self.run.trace_content_bytes + size > MAX_TRACE_CONTENT_BYTES:
            self.run.trace_content_truncated = True
            self.run.trace.append({
                "event": "trace_content_truncated",
                "limit_bytes": MAX_TRACE_CONTENT_BYTES,
                "captured_bytes": self.run.trace_content_bytes,
            })
            return
        self.run.trace_content_bytes += size
        self.run.trace.append(entry)

    def event(self, stage, status, operation, **counts):
        from filemem.runs.protocol_trace import record
        record(self.run, stage, status, operation, **counts)
