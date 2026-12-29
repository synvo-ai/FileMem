"""Checking cited dates, amounts and sources against the evidence."""

import json
import re
from decimal import localcontext
from pathlib import Path

from filemem.agent.answers.checks.currency import (
    CURRENCY_MULTIPLICATION,
    UNIT_FEE_CONTEXT,
    enumerated_subject_count,
)
from filemem.agent.answers.checks.temporal import (
    ZONED_DTSTART,
    explicit_temporal_claims,
    zone_qualified_clocks,
    zoned_clock_conversions,
)
from filemem.agent.service import RunService
from filemem.claims.citations import citation_labels
from filemem.errors import FileMemError
from filemem.claims.literal_numbers import (
    currency_values as _currency_values,
    decimal_values as _decimal_values,
)
from filemem.providers.vision_gateway import vision_active


class AnswerEvidenceChecks(RunService):
    """Checking cited dates, amounts and sources against the evidence."""

    def check_metadata_only_claims(self, answer):
        """Reject metadata-only claims contradicted by text read this turn."""
        if not re.search(
            r"\b(?:metadata[- ]only|only\s+(?:contains?|contained|provides?|provided|shows?)\s+(?:file\s+)?metadata|"
            r"no\s+(?:extractable|searchable)\s+content)\b",
            answer,
            re.I,
        ):
            return
        substantive_by_path = {}
        for item in self.run.evidence.values():
            text = (item.text or "").strip()
            if not text or re.match(r"^\[(?:source\s+file\s+)?metadata\]", text, re.I):
                continue
            substantive_by_path.setdefault(item.path.casefold(), item.path)
        if not substantive_by_path:
            return
        # A general corpus-coverage caveat may mention that *some* files were
        # metadata-only while naming separate files elsewhere in the answer.
        # Attribute the metadata claim on its own line so it cannot be attached
        # to every source mentioned anywhere in the response.
        metadata_lines = [
            line.casefold() for line in answer.splitlines()
            if re.search(
                r"\b(?:metadata[- ]only|only\s+(?:contains?|contained|provides?|provided|shows?)\s+(?:file\s+)?metadata|"
                r"no\s+(?:extractable|searchable)\s+content)\b",
                line,
                re.I,
            )
        ]
        mentioned_paths = [
            path for folded, path in substantive_by_path.items()
            if any(
                folded in line or Path(path).name.casefold() in line
                for line in metadata_lines
            )
        ]
        if mentioned_paths:
            raise FileMemError(
                "The answer describes a source as metadata-only or without extractable "
                "content, but this turn contains extracted text from that same source: "
                + json.dumps(sorted(set(Path(path).name for path in mentioned_paths)), ensure_ascii=False)
                + ". Correct the answer using the returned text and its citation labels. "
                "You may still say that a specific date or detail was not found, but do "
                "not claim the source has no content.",
                "metadata_content_conflict",
                1,
            )

    def check_calendar_timezones(self, answer):
        """Zone-qualified clocks must equal the cited record's converted start.

        A cited calendar record with a declared TZID fixes the event instant.
        "HH:MM <zone>" on the same line must equal that instant converted to the
        named zone, unless the clock is printed in another cited non-calendar
        source. Unknown zones stay unverified; nothing is case-specific.
        """
        evidence_by_label = {
            self.run.labels[item.id]: item
            for item in self.run.evidence.values()
            if item.id in self.run.labels
        }
        for line in answer.splitlines():
            cited = [evidence_by_label[label] for label in citation_labels(line)
                     if label in evidence_by_label]
            calendars = [item for item in cited
                         if Path(item.path).suffix.casefold() == ".ics"
                         and ZONED_DTSTART.search(item.text or "")]
            if not calendars:
                continue
            literal = explicit_temporal_claims("\n".join(
                item.text or "" for item in cited if item not in calendars))
            for clock, zone in zone_qualified_clocks(line):
                expected = set().union(*(
                    zoned_clock_conversions(item.text, zone) for item in calendars))
                if expected and clock not in expected and ("time", clock) not in literal:
                    label = self.run.labels[calendars[0].id]
                    raise FileMemError(
                        f"Calendar citation [{label}] declares the event start in its own "
                        f"time zone; {clock} {zone} does not match that instant converted to "
                        f"{zone} ({', '.join(sorted(expected))}). Correct the converted time "
                        "or state only the source-local time.",
                        "calendar_timezone_claim_required",
                        1,
                    )

    def currency_source_repair_options(self, items):
        """Navigation from current cited PDF units; never a grant or a send."""
        if (self.run.settings.get("harness.tool_surface") != "facade"
                or self.run.settings.get("harness.escalation_policy") == "never"
                or not vision_active({**self.run.settings, "models.vision.backend": "main"})
                or self.run.media_time.processing_remaining() <= 0
                or self.run.settings["harness.max_steps"] - self.run.calls < 2
                or self.run.tool_calls >= self.run.settings["harness.max_tool_calls"]):
            return []
        remaining = self.run.images.budget() - self.run.image_inspection_calls
        options, seen = [], set()
        for item in items:
            if len(options) >= remaining:
                break
            if Path(item.path).suffix.lower() != ".pdf" or item.start_line < 1:
                continue
            match = re.match(r"^page:(\d+)(?:$|:|/)", str(item.locator or ""))
            relative = self.run._relative(item)
            if not match or not relative.lower().endswith(".pdf"):
                continue
            page = int(match.group(1))
            key = (item.source_id, relative, page)
            if not 1 <= page <= 10000 or key in seen:
                continue
            seen.add(key)
            arguments = {"source_id": item.source_id, "path": relative,
                         "representation": "visual", "page": page}
            option = {"tool": "read", "arguments": arguments}
            if isinstance(self.run.question, str) and 0 < len(self.run.question) <= 2000:
                arguments["question"] = self.run.question
            else:
                option["required_additional_argument"] = "question"
            options.append(option)
        return options

    def currency_derivation_receipts(self, answer):
        """Validate a narrow cited fee-times-explicit-enumeration derivation."""
        if not re.search(
            r"\b(?:total|cost|fee|price|pay|how much)\b", self.run.question, re.I,
        ):
            return []
        quantity, subjects = enumerated_subject_count(self.run.question)
        if quantity is None:
            return []
        evidence_by_label = {
            self.run.labels[item.id]: item
            for item in self.run.evidence.values()
            if item.id in self.run.labels
        }
        receipts = []
        for line in answer.splitlines():
            labels = sorted(citation_labels(line))
            if not labels or not re.search(r"\b(?:total|cost|fee|retak\w*)\b", line, re.I):
                continue
            match = CURRENCY_MULTIPLICATION.search(line)
            if match is None:
                continue
            stated_quantity = match.group("count") or match.group("count_reversed")
            stated_unit_amount = (
                match.group("unit_amount") or match.group("unit_amount_reversed")
            )
            if int(stated_quantity) != quantity:
                continue
            unit_amount = _decimal_values([stated_unit_amount])
            total = _decimal_values([match.group("total")])
            if len(unit_amount) != 1 or len(total) != 1:
                continue
            unit_amount = next(iter(unit_amount))
            total = next(iter(total))
            with localcontext() as context:
                context.prec = max(28, len(unit_amount.as_tuple().digits) + len(str(quantity)) + 2)
                if unit_amount * quantity != total:
                    continue
            supporting = []
            for label in labels:
                item = evidence_by_label.get(label)
                if item is None:
                    continue
                source_text = item.text or ""
                source_amounts = _currency_values(source_text)
                if unit_amount in source_amounts and UNIT_FEE_CONTEXT.search(source_text):
                    supporting.append(item)
            if not supporting:
                continue
            receipts.append({
                "operation": "multiply",
                "quantity": quantity,
                "quantity_basis": "distinct_named_subjects_in_question",
                "quantity_items": subjects,
                "unit_amount": format(unit_amount, "f"),
                "result": format(total, "f"),
                "citation_labels": labels,
                "operands": [
                    {
                        "source_id": item.source_id,
                        "path": item.path,
                        "evidence_id": item.id,
                        "start_line": item.start_line,
                        "end_line": item.end_line,
                        "amount": format(unit_amount, "f"),
                        "unit_context": "per module/exam/subject in cited R1 text",
                    }
                    for item in supporting
                ],
                "producer": "filemem.application.currency_derivation",
                "version": "1",
            })
        return receipts

    def check_source_identity(self, answer):
        """Do not cite unopened search candidates after focused reading."""
        opened_documents = set()
        # `read_documents` is deliberately capped at three for the broad-task
        # trigger. It cannot serve as the authority for which later sources
        # were actually opened. Older checkpoints have only that legacy list.
        for encoded in (
            self.run.task_state.get("opened_documents")
            or self.run.task_state.get("read_documents", [])
        ):
            try:
                key = json.loads(encoded)
            except (TypeError, json.JSONDecodeError):
                continue
            if (isinstance(key, list) and len(key) == 2
                    and all(isinstance(part, str) for part in key)):
                opened_documents.add(tuple(key))
        if not opened_documents:
            return
        cited_labels = citation_labels(answer)
        unopened_labels = sorted({
            self.run.labels[item.id]
            for item in self.run.evidence.values()
            if self.run.labels.get(item.id) in cited_labels
            and item.id not in self.run.observation_evidence
            and (item.source_id, item.document_id) not in opened_documents
        })
        if unopened_labels:
            unopened_sources = []
            for item in self.run.evidence.values():
                label = self.run.labels.get(item.id)
                if label not in unopened_labels:
                    continue
                relative = self.run._relative(item) or str(item.path)
                unopened_sources.append(f"[{label}] {relative}")
            raise FileMemError(
                "Citations point to candidate documents that were not opened in this run. "
                "Read each cited document or remove claims that depend on it. Candidate paths: "
                + "; ".join(unopened_sources[:12]) + ". "
                "Unopened citation labels: "
                + ", ".join(f"[{label}]" for label in unopened_labels)
                + ". This checks source identity, not factual entailment.",
                "invalid_citations",
                1,
                details={
                    "reason": "citation_document_not_read",
                    "unopened_labels": unopened_labels,
                },
            )

    def cites_read_content(self, answer):
        """All cited content must have been opened or delivered as an observation."""
        cited = citation_labels(answer)
        if not cited:
            return False
        opened = set()
        for encoded in (self.run.task_state.get("opened_documents") or self.run.task_state.get("read_documents", [])):
            try:
                key = json.loads(encoded)
            except (TypeError, ValueError):
                continue
            if isinstance(key, list) and len(key) == 2 and all(isinstance(part, str) for part in key):
                opened.add(tuple(key))
        read_labels = {
            self.run.labels.get(item.id) for item in self.run.evidence.values()
            if item.start_line >= 1 and item.end_line >= item.start_line
            and (item.id in self.run.observation_evidence or (item.source_id, item.document_id) in opened)
        }
        return cited <= read_labels
