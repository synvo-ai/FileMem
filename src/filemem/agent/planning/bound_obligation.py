"""One obligation together with the evidence and sets it is bound to."""

import re
from functools import cached_property
from pathlib import Path

from filemem.claims.citations import citation_labels
from filemem.errors import FileMemError

COMPUTED_TYPES = {"NUMERIC-TABLE", "AGGREGATE"}


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class BoundObligation:
    """One obligation together with the evidence and sets it is bound to.

    ``answer`` is the text under review, or None while the plan is only being
    updated. Facts are computed on first use.
    """

    def __init__(self, run, item, answer):
        self.run = run
        self.item = item
        self.answer = answer
        self.claim_type = item["claim_type"]
        self.labels = set(item["support_labels"])

    @cached_property
    def support(self):
        return [evidence for evidence in self.run.evidence.values()
                if self.run.labels.get(evidence.id) in self.labels]

    @cached_property
    def support_text(self):
        return " ".join(evidence.text for evidence in self.support)

    @property
    def cited_labels(self):
        return citation_labels(self.answer)

    @property
    def answer_without_citations(self):
        return re.sub(r"\[\d+\]", "", self.answer)

    @property
    def is_set_claim(self):
        return (self.item["route"] == "set" or self.claim_type == "AGGREGATE"
                or bool(self.item.get("set_id")))

    @cached_property
    def set_receipts(self):
        set_id = self.item.get("set_id")
        return [receipt for receipt in self.run.coverage_receipts
                if set_id and receipt.get("set_id") == set_id and not receipt.get("superseded")]

    @cached_property
    def complete_set_receipts(self):
        return [receipt for receipt in self.set_receipts
                if receipt.get("complete") is True and receipt.get("exhaustive") is True]

    @cached_property
    def has_computed_result(self):
        """Whether the application computed the value from a complete bound set."""
        return self.claim_type in COMPUTED_TYPES and any(
            (receipt.get("reduction") or {}).get("certifiable") is True
            or (self.claim_type == "AGGREGATE" and isinstance(receipt.get("count"), int)
                and is_number(receipt["count"]))
            for receipt in self.complete_set_receipts
        )

    @cached_property
    def set_members(self):
        return {
            (member[0], member[1])
            for receipt in self.complete_set_receipts
            for member in receipt.get("member_refs") or []
            if isinstance(member, (tuple, list)) and len(member) == 2
            and isinstance(member[0], str) and isinstance(member[1], str)
        }

    def files_of(self, labels):
        """Return (source id, relative path) of the files behind these labels."""
        files = set()
        for evidence in self.run.evidence.values():
            if self.run.labels.get(evidence.id) not in labels:
                continue
            path = Path(evidence.path)
            try:
                source = self.run.app._source(evidence.source_id)
                if path.is_absolute():
                    path = path.relative_to(Path(source["root"]))
            except (FileMemError, ValueError, TypeError):
                continue
            files.add((evidence.source_id, path.as_posix()))
        return files

    @cached_property
    def computed_reductions(self):
        """Application-computed values over any complete set of this run."""
        reductions = [receipt.get("reduction") or {} for receipt in self.run.coverage_receipts
                      if receipt.get("complete")]
        return [reduction for reduction in reductions if reduction.get("certifiable") is True]

    @cached_property
    def complete_counts(self):
        return [receipt["count"] for receipt in self.run.coverage_receipts
                if receipt.get("complete") and receipt.get("exhaustive")
                and is_number(receipt.get("count"))]


def operand_files(reduction):
    """Return (source id, path) of every file that contributed to a value."""
    return {
        (operand["source_id"], operand["path"]) for operand in reduction.get("operands") or []
        if isinstance(operand, dict) and operand.get("source_id") and operand.get("path")
    }
