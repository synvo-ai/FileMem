"""Checking that cited sources contain the dates and times an answer states."""

import json
from pathlib import Path

from filemem.agent.answers.checks.temporal import (
    QUESTION_SCOPE_NONASSERTION,
    calendar_support_text,
    explicit_temporal_claims,
    zone_qualified_clocks,
    zoned_clock_conversions,
)
from filemem.agent.service import RunService
from filemem.claims.citations import citation_labels
from filemem.errors import FileMemError

_MAX_HINTS = 12


def _is_calendar(item):
    return Path(item.path).suffix.casefold() == ".ics"


def _support_text(item, line):
    """Return the text that can support a date; calendar bookkeeping cannot."""
    text = item.text or ""
    return calendar_support_text(text, line) if _is_calendar(item) else text


class DateChecks(RunService):
    """Checking that cited sources contain the dates and times an answer states."""

    def check(self, answer):
        """Require every date or time on a cited line to occur in its sources."""
        evidence = {
            self.run.labels[item.id]: item
            for item in self.run.evidence.values() if item.id in self.run.labels
        }
        for line in answer.splitlines():
            cited = citation_labels(line)
            claims = explicit_temporal_claims(line) if cited else set()
            if not claims:
                continue
            items = [evidence[label] for label in cited if label in evidence]
            unsupported = claims - explicit_temporal_claims(
                "\n".join(_support_text(item, line) for item in items))
            unsupported -= self._dates_of_stated_gaps(line)
            unsupported -= self._converted_clocks(line, items)
            if unsupported:
                raise self._error(line, cited, unsupported, evidence)

    def _dates_of_stated_gaps(self, line):
        """Return dates that the line only repeats from the question to name a gap.

        A clause such as "no record for <date>" states no date of its own. It
        counts only if all its dates come from the question, and a date that
        also occurs elsewhere on the line still needs support.
        """
        asked = explicit_temporal_claims(self.run.question)
        dates, rest, position = set(), [], 0
        for match in QUESTION_SCOPE_NONASSERTION.finditer(line):
            values = explicit_temporal_claims(match.group())
            if values and values <= asked:
                dates |= values
                rest.append(line[position:match.start()])
                position = match.end()
        if not dates:
            return dates
        rest.append(line[position:])
        return dates - explicit_temporal_claims(" ".join(rest))

    @staticmethod
    def _converted_clocks(line, items):
        """Return times that are a cited event's start in the time zone named."""
        return {
            ("time", clock) for clock, zone in zone_qualified_clocks(line)
            if any(_is_calendar(item) and clock in zoned_clock_conversions(item.text, zone)
                   for item in items)
        }

    def _opened_documents(self):
        opened = set()
        state = self.run.task_state
        for encoded in state.get("opened_documents") or state.get("read_documents", []):
            try:
                key = json.loads(encoded)
            except (TypeError, json.JSONDecodeError):
                continue
            if (isinstance(key, list) and len(key) == 2
                    and all(isinstance(part, str) for part in key)):
                opened.add(tuple(key))
        return opened

    def _matching_evidence(self, line, unsupported, evidence):
        """Find evidence with a missing value: (label, place) opened, places unopened."""
        documents = self._opened_documents()
        opened, unopened = [], []
        for label, item in evidence.items():
            if not unsupported & explicit_temporal_claims(_support_text(item, line)):
                continue
            path = self.run._relative(item) or str(item.path)
            place = f"{path} lines {item.start_line}-{item.end_line}"
            if (item.id in self.run.observation_evidence
                    or (item.source_id, item.document_id) in documents):
                opened.append((label, place))
            else:
                unopened.append(place)
        return opened, unopened

    def _error(self, line, cited, unsupported, evidence):
        opened, unopened = self._matching_evidence(line, unsupported, evidence)
        if opened:
            hint = (
                " Current evidence labels containing a matching temporal value: "
                + "; ".join(f"[{label}] {place}" for label, place in opened[:_MAX_HINTS])
                + ". Put one matching citation on the same answer line."
            )
        elif unopened:
            hint = (
                " Unopened search candidates contain a matching temporal value: "
                + "; ".join(unopened[:_MAX_HINTS])
                + ". Read a candidate source before citing it."
            )
        else:
            hint = (
                " No currently selected evidence excerpt contains the value; read "
                "the source range that establishes it before retaining the claim."
            )
        values = ", ".join(value for _, value in sorted(unsupported))
        return FileMemError(
            "Explicit date/time claim(s) " + values
            + " do not appear in the content cited on the same line. Correct the "
            "citation, inspect the source range that contains those values, or "
            "remove the unsupported date/time detail. On the affected answer line, "
            "the unsupported values are " + values + " and its citations are "
            + ", ".join(f"[{label}]" for label in sorted(cited)) + "." + hint,
            "cited_temporal_claim_required",
            1,
            details={
                "reason": "temporal_support_missing",
                "unsupported_values": sorted(f"{kind}:{value}" for kind, value in unsupported),
                "cited_labels": sorted(cited),
                "matching_opened_labels": sorted({label for label, _ in opened}),
                "matching_unopened_candidate": bool(unopened),
            },
        )
