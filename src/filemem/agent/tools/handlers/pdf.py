"""Focused reads of PDF pages that must be seen, not only extracted."""

import re

from filemem.agent.perception.documents.limits import pdf_render_profile
from filemem.agent.perception.query_keys import pdf_visual_manifest_query_hash
from filemem.agent.service import RunService
from filemem.errors import FileMemError
from filemem.providers.vision_gateway import vision_active

_PAGE_LOCATOR = re.compile(r"^page:(\d+)(?:$|:)")


def _page_of(item):
    match = _PAGE_LOCATOR.match(str(item.locator or ""))
    return int(match.group(1)) if match else None


class PdfHandlers(RunService):
    """Focused reads of PDF pages that must be seen, not only extracted."""

    def read_table(self, request):
        """Read the text at a line locator, then refine the table it shows."""
        args = request.args
        self.run.filesystem.resolve({"source_id": args["source_id"], "path": args["path"]})
        result, evidence = self._read_text(args)
        return self.run.pdf_pages.refine_table(
            result, evidence, args["source_id"], args["path"], args["question"])

    def read_pages(self, request):
        """Answer a focused question from one or several rendered pages."""
        from filemem.knowledge.evidence.observation_queries import query_dependency

        dependency = query_dependency(request.args["question"])
        # Delivery accounting must see the question that was actually asked.
        args = request.args = {**request.args, "question": dependency["effective_query"]}
        self.run.filesystem.resolve({"source_id": args["source_id"], "path": args["path"]})
        if "page" in args or "pages" in args:
            result, evidence = {
                "evidence": [], "coverage": "Explicitly selected rendered PDF pages only.",
            }, []
        else:
            result, evidence = self._read_text(args)
            if not evidence:
                raise FileMemError(
                    "Read an extracted PDF page first so the visual request can target a located page.",
                    "invalid_tool", 2,
                )
        pages = self._selected_pages(args, evidence)
        if len(pages) > 1 or (args.get("count_target") and pages):
            return self.run.joint_pages.inspect(
                args, evidence, result, dependency=dependency)
        if len(pages) != 1:
            raise self._ambiguous_page(evidence)
        _, resolved, _ = self.run.filesystem.resolve(
            {"source_id": args["source_id"], "path": args["path"]}
        )
        observed = self._look_at_page(args, resolved, pages[0])
        if observed:
            self._attach_observation(result, args, resolved, pages[0], observed, dependency)
        return result

    def _read_text(self, args):
        """Read and record the located text; return the wire result and raw evidence."""
        result = self.run.app.read_document(
            args["source_id"], args["path"], args.get("start_line", 1), args.get("limit", 1))
        evidence = result.get("evidence", [])
        self.run.ledger.record(evidence)
        self.run.ledger.select(evidence)
        result["evidence"] = [self.run.ledger.wire_evidence(item) for item in evidence]
        return result, evidence

    def _selected_pages(self, args, evidence):
        if "page" in args:
            return [args["page"]]
        if "pages" in args:
            return args["pages"]
        if len(evidence) == 1 and "start_line" in args:
            navigation = self.run.app.pdf_navigation(evidence, "", start_line=args["start_line"])
            return [choice["page"] for choice in navigation["pages"]]
        return sorted({page for item in evidence if (page := _page_of(item)) is not None})

    @staticmethod
    def _ambiguous_page(evidence):
        starts = {}
        for item in evidence:
            page = _page_of(item)
            if page is None:
                continue
            try:
                line = int(item.start_line)
            except (TypeError, ValueError):
                continue
            starts[page] = min(line, starts.get(page, line))
        choices = ", ".join(
            f"page {page} at start_line {starts[page]}" for page in sorted(starts)[:8]
        )
        detail = f" Available extracted page starts: {choices}." if choices else ""
        return FileMemError(
            "A focused PDF visual read must resolve to exactly one page; "
            "choose a start_line from one page below and retry." + detail,
            "invalid_tool", 2,
        )

    def _look_at_page(self, args, resolved, page_number):
        """Return the page observation, reusing a stored one for the same question."""
        budget = self.run.images.budget()
        if self.run.image_inspection_calls >= budget:
            raise FileMemError(
                f"This answer reached the {budget}-page visual inspection budget; state the remaining visual coverage limitation.",
                "vision_inspection_budget", 1,
            )
        settings = {**self.run.settings, "models.vision.backend": "main"}
        if not vision_active(settings):
            raise FileMemError(
                "Focused PDF visual inspection requires a vision-capable answering model and the main vision route.",
                "parser_vision_disabled", 1,
            )
        stored = self.run.media_time.cached_query_text(
            args["source_id"], resolved, "builtin.pdf.visual.query",
            pdf_visual_manifest_query_hash(args["question"], page_number))
        if stored is not None:
            self.run.image_inspection_calls += 1
            return stored
        try:
            image = self._render_page(resolved, page_number, explicit="page" in args)
            observed, _ = self.run.media_time.describe_with_usage(
                settings,
                image,
                "Inspect only visible content and annotations on this rendered PDF page. "
                "Answer the focused question from this page and state uncertainty: "
                + args["question"],
                args["source_id"], resolved,
                lambda *_args, **_kwargs: self.run.authorize_send(),
                lambda: self.run.check(rehash=True),
                tool="pdf_query_visual",
            )
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            raise FileMemError(
                f"Focused PDF page rendering or vision inspection failed: {type(exc).__name__}",
                "parser_vision_provider", 1,
            ) from exc
        return observed

    def _render_page(self, resolved, page_number, *, explicit):
        import fitz

        with fitz.open(str(resolved)) as pdf:
            if not 1 <= page_number <= pdf.page_count:
                if explicit:
                    raise FileMemError(
                        "Requested PDF page is outside the current page range. "
                        "Use a located page number within the returned bounds.",
                        "invalid_tool", 2,
                        details={"page": page_number, "page_count": pdf.page_count},
                    )
                raise FileMemError(
                    "The extracted page locator is outside the current PDF version.",
                    "stale_evidence", 4,
                )
            self.run.image_inspection_calls += 1
            page = pdf.load_page(page_number - 1)
            scale, _render = pdf_render_profile(page.rect.width, page.rect.height)
            return page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False).tobytes("png")

    def _attach_observation(self, result, args, resolved, page_number, observed, dependency):
        query_hash = pdf_visual_manifest_query_hash(args["question"], page_number)
        registered = self.run.observation_store.register(
            args["source_id"], resolved,
            {"mode": "visual_query", "query": args["question"],
             "query_dependency": dependency,
             "_manifest_query_hash": query_hash,
             "status": "ok", "coverage": {"processed_units": 1, "expected_units": 1},
             "observations": [{
                 "locator": f"page:{page_number}:visual_query",
                 "page": page_number, "observation": observed,
             }]},
            "builtin.pdf.visual.query",
            context=f"pdf-visual-query:{page_number}:{query_hash}",
        )
        result["visual_observations"] = registered["observations"]
        result["evidence"].extend(registered.get("evidence", []))
        result["coverage"] = (
            result.get("coverage", "")
            + " One focused rendered-page visual observation was added separately from extracted source text."
        )
        result["visual_page_sweep"] = self._page_sweep(args, resolved, page_number)

    def _page_sweep(self, args, resolved, page_number):
        """Record which pages of this file have been seen so far."""
        entry = self.run.pdf_pages.note_pages_seen(
            args["source_id"], args["path"], self.run.app._content_hash(resolved), [page_number])
        if entry["page_count"] is None:
            try:
                import fitz
                with fitz.open(str(resolved)) as pdf:
                    entry["page_count"] = pdf.page_count
            except (ImportError, OSError, RuntimeError, ValueError):
                pass
        return self.run.pdf_pages.visual_sweep_receipt(entry)
