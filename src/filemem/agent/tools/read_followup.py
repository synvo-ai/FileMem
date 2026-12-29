"""What a finished read makes available: page choices, related names, read sources."""

import re
from collections import Counter

from filemem.agent.service import RunService
from filemem.providers.vision_gateway import vision_active


def _word_set(text):
    return {token.casefold() for token in re.findall(r"\w+", text)}


def _filename_words(path):
    return _word_set(str(path or "").replace("_", " ").replace("-", " "))


class ReadFollowup(RunService):
    """What a finished read makes available: page choices, related names, read sources."""

    def after_read(self, read, result):
        """Update navigation state and add navigation hints to a read's result."""
        if read.batch:
            documents = [doc for doc in result.get("documents", []) if isinstance(doc, dict)]
            items = [item for doc in documents for item in doc.get("evidence", [])]
        else:
            items = list(result.get("evidence", []))
            self._offer_pdf_pages(read, result, items)
        items = [item for item in items if isinstance(item, dict)]
        self._note_sources_read(read, items)
        self._suggest_related_names(read, result, items)

    def _offer_pdf_pages(self, read, result, items):
        """List pages the model could look at when text alone may not be enough."""
        args = read.args
        budget = self.run.images.budget()
        if (read.suffix != ".pdf" or args.get("representation") in {"text", "visual"}
                or result.get("visual_observations")
                or self.run.settings.get("harness.escalation_policy") == "never"
                or not vision_active({**self.run.settings, "models.vision.backend": "main"})
                or self.run.image_inspection_calls >= budget):
            return
        evidence = []
        for item in items:
            known = self.run.evidence.get(item.get("evidence_id")) if isinstance(item, dict) else None
            if (known is not None and known.source_id == args.get("source_id")
                    and self.run._relative(known) == args.get("path")):
                evidence.append(known)
        if not evidence:
            return
        navigation = self.run.app.pdf_navigation(evidence, args.get("question") or self.run.question)
        pages = [choice for choice in navigation["pages"] if 1 <= choice["page"] <= 10000]
        if not pages and not navigation.get("text_scope"):
            return
        remaining = budget - self.run.image_inspection_calls
        joint_limit = min(remaining, self.run.settings.get("models.vision.max_images_per_request", 1))
        joint_hint = (
            f" For a joint look at 2–{joint_limit} exact pages of this PDF, "
            "use pages instead of page or start_line in the same focused visual read."
            if joint_limit > 1 else ""
        )
        result["pdf_navigation"] = {
            **navigation,
            "kind": "navigation_only",
            "pages": pages[:remaining],
            "hint": "Ranked pages intersect the returned text. If text_scope lists "
                    "unlocated ranges, those native pages have no located indexed text "
                    "and may contain visual content. Neither the text nor these page "
                    "choices establish whole-document absence or spatial bindings. "
                    "Use read with representation=visual, a focused question, and a "
                    "specific page from available navigation when needed." + joint_hint,
        }

    def _note_sources_read(self, read, items):
        question_names = set().union(*(
            _word_set(phrase)
            for phrase in self.run.question_anchors.name_phrases(self.run.question)
        ))
        followed = self.run.profile_navigation_search_refs.values()
        for item in items:
            path = item.get("path")
            source_id = item.get("source_id") or read.args.get("source_id")
            if isinstance(path, str) and isinstance(source_id, str):
                ref = (source_id, path)
                self.run.profile_question_anchor_read_refs.add(ref)
                if any(ref in refs for refs in followed):
                    self.run.profile_navigation_read_refs.add(ref)
            if item.get("citable") is True and question_names & _filename_words(path):
                self.run.question_anchor_content_read = True

    def _suggest_related_names(self, read, result, items):
        """Name people and things linked to the question's subject in the read text."""
        from filemem.knowledge.evidence.profile_discovery import relationship_names

        if not self.run.profile.is_required():
            return
        counts = Counter()
        for item in items:
            counts.update(relationship_names(str(item.get("text") or "")))
        anchors = set(self.run.question_anchors.profile_queries("")) | {
            token.casefold() for token in re.findall(r"\b[A-Z]{2,}\b", self.run.question)
        }
        suggestions = [
            {"term": term, "occurrences": count}
            for term, count in counts.most_common()
            if len(term) >= 4 and not any(token.casefold() in anchors for token in term.split())
        ][:4]
        if not anchors or not suggestions:
            return
        result["profile_navigation_candidates"] = {
            "items": suggestions,
            "status": "unverified_search_hints",
            "instruction": (
                "These relationship-linked names are extracted from read text for navigation only. "
                "They are not claims or evidence; search a relevant exact term and read its results."
            ),
        }

        def first(key):
            found = (item[key] for item in items if isinstance(item.get(key), str))
            return next(found, read.args.get(key))

        origin = (first("source_id"), first("path"))
        if all(isinstance(part, str) for part in origin):
            for item in suggestions:
                self.run.profile_navigation_candidates[item["term"]] = origin
