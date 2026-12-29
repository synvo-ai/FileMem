"""Pointing to media whose text is missing from a set or search result."""

import json
import re
from pathlib import Path

from filemem.agent.service import RunService
from filemem.ingestion import AUDIO_SUFFIXES, IMAGE_SUFFIXES, VIDEO_SUFFIXES


class MediaRecovery(RunService):
    """Pointing to media whose text is missing from a set or search result."""

    @staticmethod
    def action_for_path(path, status=None):
        suffix = Path(str(path)).suffix.lower()
        if suffix in {".pdf", ".docx", ".pptx", ".xlsx"}:
            # Prefer already indexed native text. Escalate only when the
            # catalog says content is unavailable, keeping MinerU for OCR and
            # layout work instead of reprocessing every ready document.
            return "read" if status in {None, "ready"} else "parse_document"
        if suffix in AUDIO_SUFFIXES:
            # A ready audio catalog entry already has durable transcript units;
            # read those first and reserve ASR promotion for missing content.
            return "read" if status == "ready" else "transcribe_audio"
        if suffix in VIDEO_SUFFIXES:
            return "caption_video_sparse"
        if suffix in IMAGE_SUFFIXES:
            return "read"
        return "read"

    def candidate_page(self, inventory):
        """Present one catalog inventory as candidates plus its coverage."""
        return {
            "candidates": [
                {
                    **item,
                    "recommended_action": self.action_for_path(
                        item["path"], item.get("status"),
                    ),
                }
                for item in inventory["items"]
            ],
            "coverage": {
                key: value for key, value in inventory.items()
                if key != "items"
            },
        }

    def document_candidate_page(self, source_id=None, offset=0, limit=8):
        return self.candidate_page(self.run.app.list_document_candidates(
            source_id, min(limit, 8), offset,
        ))

    def navigation_pages(self, source_id):
        """A small metadata-only page of every media type and of documents."""
        return {
            "modalities": {
                modality: self.candidate_page(
                    self.run.app.list_media_candidates(modality, source_id, 8, 0))
                for modality in ("video", "image", "audio")
            },
            "documents": self.document_candidate_page(source_id),
        }

    @staticmethod
    def requested_family_extension_groups(question):
        """Return explicitly named format groups for cross-format questions."""
        text = str(question or "").casefold()
        groups = []
        if re.search(r"\bpdfs?\b", text):
            groups.append({"pdf"})
        if re.search(r"\b(?:audio|recordings?|voice\s+(?:notes?|memos?))\b", text):
            groups.append({suffix.lstrip(".") for suffix in AUDIO_SUFFIXES})
        if re.search(r"\b(?:videos?|movies?)\b", text):
            groups.append({suffix.lstrip(".") for suffix in VIDEO_SUFFIXES})
        if re.search(r"\b(?:images?|photos?|pictures?)\b", text):
            groups.append({suffix.lstrip(".") for suffix in IMAGE_SUFFIXES})
        if re.search(r"\b(?:docx|word\s+documents?)\b", text):
            groups.append({"docx"})
        return groups if len(groups) >= 2 else None

    @staticmethod
    def requested_family_extensions(question):
        groups = MediaRecovery.requested_family_extension_groups(question)
        return set().union(*groups) if groups else None

    @staticmethod
    def search_tokens(text):
        return {
            token.casefold()
            for token in re.findall(r"[^\W_]+(?:[.\-][^\W_]+)*", str(text), re.UNICODE)
            if len(token) >= 3
        }

    @staticmethod
    def _identifier_like(token):
        return (any(ch.isdigit() for ch in token)
                or any(ch in "-_." for ch in token.strip("-_.")))

    def note_recovery_page(self, *pages):
        for page in pages:
            self.run.recovery_known_tokens |= self.search_tokens(
                json.dumps(page, ensure_ascii=False, default=str))

    def recovery_search_makes_progress(self, query):
        """True when a post-recovery text query carries a newly learned exact lead.

        A lead is an identifier-shaped token that is absent from the question
        and from earlier queries but present in observed source content or the
        recovery navigation page.  Paraphrases and unobserved guesses do not
        count, so recovery still redirects non-progress searches.
        """
        known_question = self.search_tokens(self.run.question)
        fresh = {
            token for token in self.search_tokens(query)
            if self._identifier_like(token)
            and token not in known_question
            and token not in self.run.facade_searched_tokens
        }
        if not fresh:
            return False
        pool = set(self.run.recovery_known_tokens)
        for item in self.run.evidence.values():
            pool |= self.search_tokens(f"{item.path} {item.text[:20000]}")
        return bool(fresh & pool)

    def attach_partial(self, result, args):
        """Expose bounded navigation when a text set leaves body coverage partial."""
        text_coverage = result.get("text_coverage")
        if (
            not args.get("text")
            or not isinstance(text_coverage, dict)
            or text_coverage.get("status") != "partial"
            or int(text_coverage.get("metadata_only_rows") or 0) <= 0
            or self.run.media_recovery_surfaced
        ):
            return
        result["media_recovery"] = {
            "reason": (
                "The text-filtered set has partial indexed-body coverage and "
                "contains metadata-only catalog rows."
            ),
            "instruction": (
                "Review this bounded media metadata page as navigation only. "
                "Inspect a plausible candidate with its recommended_action "
                "before making a claim about its contents; if none is relevant, "
                "report the text-coverage gap."
            ),
            **self.navigation_pages(args.get("source_id")),
        }
        self.run.media_recovery_surfaced = True
        self.note_recovery_page(result["media_recovery"])
