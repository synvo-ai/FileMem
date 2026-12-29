"""Choosing which source to read at higher fidelity next."""

import json
import re
from pathlib import Path

from filemem.agent.service import RunService
from filemem.claims.citations import citation_labels
from filemem.errors import FileMemError
from filemem.harness.contracts import ToolCall
from filemem.ingestion import IMAGE_SUFFIXES, VIDEO_SUFFIXES
from filemem.knowledge.calibration.certification import unread_visual_pages
from filemem.providers.vision_gateway import vision_active


class Escalation(RunService):
    """Choosing which source to read at higher fidelity next."""

    _VISUAL_ASSERTION = re.compile(
        r"\b(layout|visual|chart|diagram|image|picture|colou?r|appearance|rendered)\b", re.I)
    _HEDGE = re.compile(
        r"\b(not|no|never|cannot|unable|without|unverified|unchecked|unknown)\b|n't", re.I)

    def pptx_promotion_gate(self, answer):
        """Promote native deck summaries only for decks the answer actually cites.

        Each target is tied to a claim (a deck cited in the answer), its own
        observation state (a parsed observation of that same deck) and its
        missing capability (visual assertions, or an incomplete native
        presentation projection).  Observations of other files do not satisfy
        the gate, and decks that are not cited are never parsed.
        """
        if not (
            self.run.plan.is_required()
            and any(
                receipt.get("extension") == "pptx"
                and "presentation_fields" in receipt.get("fields", [])
                for receipt in self.run.coverage_receipts[-1:]
            )
        ):
            return
        receipt_complete = self.run.coverage_receipts[-1].get("complete") is True
        pieces = [
            piece for piece in re.split(r"(?<=[.!?])\s+|\n+", answer) if piece.strip()
        ]
        label_to_item = {
            self.run.labels[item.id]: item
            for item in self.run.evidence.values()
            if item.id in self.run.labels
            and Path(item.path).suffix.casefold() == ".pptx"
            and item.start_line >= 1 and item.end_line >= item.start_line
        }
        first_cited = {}
        asserts_visual = set()
        for order, piece in enumerate(pieces):
            cited = citation_labels(piece) & set(label_to_item)
            visual = bool(
                self._VISUAL_ASSERTION.search(piece) and not self._HEDGE.search(piece)
            )
            for label in cited:
                first_cited.setdefault(label, order)
                if visual:
                    asserts_visual.add(label)

        def observed_decks():
            return {
                (self.run.evidence[eid].source_id, str(self.run.evidence[eid].path))
                for eid in self.run.observation_evidence if eid in self.run.evidence
            }

        def pending():
            observed = observed_decks()
            return sorted(
                (
                    label for label in first_cited
                    if (not receipt_complete or label in asserts_visual)
                    and (label_to_item[label].source_id, str(label_to_item[label].path))
                    not in observed
                ),
                key=lambda label: (first_cited[label], label),
            )

        targets = pending()
        if not targets:
            return
        if not self.run.presentation_promotion_attempted:
            self.run.presentation_promotion_attempted = True
            # A second full Office promotion is only safe when enough
            # deadline remains for the document parser and publication
            # checks.  Otherwise spend the bounded budget on one target
            # and fail closed instead of letting a retry turn into a
            # request timeout.
            promotion_limit = self.run.stored_pages.pptx_promotion_limit(self.run.deadline - self.run.clock())
            for rank, label in enumerate(targets[:promotion_limit], start=1):
                if self.run.tool_calls >= self.run.settings["harness.max_tool_calls"]:
                    break
                candidate = label_to_item[label]
                try:
                    self.run.trace.append({
                        "event": "controller_pptx_promotion",
                        "rank": rank,
                        "source_id": candidate.source_id,
                        "path": self.run._relative(candidate),
                    })
                    with self.run.controller_scope():
                        self.run.execute(ToolCall(
                            "controller-pptx-promotion",
                            "parse_document",
                            json.dumps({
                                "source_id": candidate.source_id,
                                "path": self.run._relative(candidate),
                            }),
                        ))
                except FileMemError as exc:
                    if exc.code in {"state_changed", "stale_evidence", "cancelled"}:
                        raise
            targets = pending()
            if not targets:
                return
        raise FileMemError(
            "PPTX claims need a promoted document observation of each cited deck "
            "(missing: " + ", ".join(label_to_item[label].path for label in targets[:4])
            + "); call parse_document on those decks before publication or drop the claim.",
            "presentation_promotion_required",
            1,
        )

    def priority(self, item, query, accepted_tools, fallback_seconds,
                             expected_calls=1):
        """Generic query relevance per observed call latency, with fallback."""
        query_terms = {
            token.casefold()
            for token in re.findall(r"[\w-]+", str(query or ""), re.UNICODE)
            if len(token) >= 3
        }
        terms = {
            token.casefold()
            for token in re.findall(
                r"[\w-]+", f"{item.path} {item.text}", re.UNICODE
            )
            if len(token) >= 3
        }
        relevance = float(getattr(item, "score", 0.0) or 0.0)
        if query_terms:
            relevance += len(query_terms & terms) / len(query_terms)
        relevance = max(0.05, relevance)
        elapsed = self.run.action_costs.vision_latency_ms(
            item.source_id, item.path, accepted_tools
        )
        call_count = max(1, int(expected_calls))
        total_elapsed = elapsed * call_count if elapsed is not None else None
        denominator = (max(1.0, total_elapsed / 1000.0)
                       if total_elapsed is not None else fallback_seconds)
        return relevance / denominator, total_elapsed

    def options(self, limit=6):
        """Unread higher-fidelity views, ranked by relevance per observed cost."""
        if self.run.settings.get("harness.escalation_policy", "certified") == "never":
            return []
        if not vision_active(self.run.settings):
            return []
        options = []

        for item in self.run.evidence.values():
            if item.id in self.run.observation_evidence:
                continue
            relative = self.run._relative(item)
            suffix = Path(item.path).suffix.lower()
            if relative is None:
                continue
            labels = []
            accepted_tools = set()
            fallback_seconds = 4.0
            if suffix == ".pdf":
                # A generic abstention is not evidence that visual content is
                # needed. Only offer page inspection when the user request
                # asks for a visual property or mark; text-only R1 questions
                # should not enter an expensive, unrelated perception retry.
                if not self.run.pdf_pages.question_needs_visual_inspection(self.run.question):
                    continue
                for page, images in unread_visual_pages(item.text):
                    plural = "image" if images == 1 else "images"
                    labels.append(
                        f"source_id {item.source_id} path {relative} page {page} "
                        f"({images} embedded {plural} not read as text)"
                    )
                    accepted_tools = {"pdf_visual", "pdf_query_visual"}
                    fallback_seconds = 3.0
            elif suffix in IMAGE_SUFFIXES:
                labels.append(
                    f"source_id {item.source_id} path {relative} (image; only its "
                    "indexed description or metadata was read)"
                )
                accepted_tools = {"inspect_image"}
            elif suffix in VIDEO_SUFFIXES:
                labels.append(
                    f"source_id {item.source_id} path {relative} (video; use "
                    "video_frontier or scan_video_keyframes before inspecting frames)"
                )
                match = re.search(
                    r"\bduration_seconds:\s*([0-9]+(?:\.[0-9]+)?)",
                    item.text or "", re.I,
                )
                duration = float(match.group(1)) if match else None
                expected_calls = self.run.video_budget.sparse_call_estimate(duration)
                accepted_tools = {"portable_vision"}
                fallback_seconds = 8.0 * expected_calls
            else:
                expected_calls = 1
            if not labels:
                continue
            priority, _ = self.priority(
                item, self.run.question, accepted_tools, fallback_seconds,
                expected_calls=(expected_calls if suffix in VIDEO_SUFFIXES else 1),
            )
            for label in labels:
                options.append((priority, str(relative), label))
        options.sort(key=lambda row: (-row[0], row[1], row[2]))
        return list(dict.fromkeys(row[2] for row in options))[:limit]
