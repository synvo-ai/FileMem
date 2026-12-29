"""Keeping the conversation inside the model's context window."""

import json

from filemem.providers import request_budget
from filemem.agent.service import RunService
from filemem.runs.metrics import measured


def _size(message):
    return len(json.dumps(message, ensure_ascii=False).encode())


class ContextCompactor(RunService):
    """Keeping the conversation inside the model's context window."""

    @measured("context_compaction")
    def compact_context(self, messages):
        """Shorten old tool results, oldest first; keep call pairing and lineage."""
        from filemem.knowledge.policy.step_context import compact_claim_feedback

        messages = compact_claim_feedback(messages, self.run.claim_feedback_refs)
        observed_pages = self._observed_pages()
        replacements = {}
        for index, message in enumerate(messages):
            if message.get("role") == "tool":
                summary = self.run.compacted_result.summarize(message["content"], observed_pages)
                if summary is not None:
                    replacements[index] = {**message, "content": json.dumps(summary, ensure_ascii=False)}
        compacted, count = self.run.knowledge.compact_steps(messages, replacements)
        if not self._fits(compacted):
            compacted = list(compacted)
            for index, replacement in sorted(replacements.items()):
                if _size(replacement) >= _size(compacted[index]):
                    continue
                compacted[index] = replacement
                count += 1
                if self._fits(compacted):
                    break
        self.run.compacted_observations += count
        return compacted

    def _fits(self, messages):
        return request_budget.fits(self.run.settings, messages, self.run.model_tools)

    def _observed_pages(self):
        """Return the offsets already delivered, by stored result."""
        pages = {}
        for encoded in self.run.task_state.get("pages", []):
            try:
                ref, offset = json.loads(encoded)
            except (TypeError, ValueError):
                continue
            if isinstance(ref, str) and type(offset) is int and offset >= 0:
                pages.setdefault(ref, set()).add(offset)
        return pages
