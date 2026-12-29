"""Asking one question about several rendered PDF pages at once."""

import hashlib
import json
import re
import tempfile
from dataclasses import dataclass

from filemem.agent.perception.documents.limits import MAX_JOINT_PDF_PAGES, pdf_render_profile
from filemem.agent.service import RunService
from filemem.errors import FileMemError
from filemem.ingestion.capabilities import CAPABILITIES
from filemem.core.security import hash_file
from filemem.providers.vision_gateway import MAX_UPLOAD_BYTES, vision_active

_PRODUCER = "builtin.pdf.visual.joint_query"
_PAGE_LOCATOR = re.compile(r"^page:(\d+)(?:$|:)")


def _sha256_json(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class _Selection:
    """The pages to look at, the evidence that led to each, and what to ask."""

    source_id: str
    path: str
    question: str
    pages: dict
    requested_pages: list | None
    count_target: str | None


@dataclass(frozen=True)
class _Rendering:
    """The rendered pages of one file version."""

    version: str
    page_count: int
    images: list
    inputs: list


class JointPageInspection(RunService):
    """Asking one question about several rendered PDF pages at once.

    The answer is one finding about all pages together. With a count target
    the model returns one number per page, and the application adds them up.
    """

    def inspect(self, args, evidence, text_result, *, dependency=None):
        """Add the joint finding to the result of the text read."""
        selection = self._select(args, evidence)
        settings = {**self.run.settings, "models.vision.backend": "main"}
        self._require_capacity(selection, evidence, settings)
        _, resolved, _ = self.run.filesystem.resolve(
            {"source_id": selection.source_id, "path": selection.path})
        self.run.check(rehash=True)
        try:
            rendering = self._render(selection, resolved)
            request = self._request(selection, rendering.inputs)
            query_hash = _sha256_json(request)
            finding = self._ask(selection, rendering.images, settings, resolved, query_hash)
        except FileMemError:
            raise
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            raise FileMemError("Joint PDF rendering or vision inspection failed; no automatic retry.",
                             "parser_vision_provider", 1) from exc
        self.run.check(rehash=True)
        if self.run.app._content_hash(resolved) != rendering.version:
            raise FileMemError("Joint PDF source changed before publication.", "stale_evidence", 4)
        if not isinstance(finding, str) or not finding.strip():
            raise FileMemError("Joint PDF inspection returned no usable finding; no automatic retry.",
                             "parser_vision_provider", 1)
        visual = self._register(
            selection, resolved, rendering, request, query_hash, finding, dependency)
        self._extend(text_result, visual)
        self._add_receipts(text_result, selection, rendering, finding, visual)
        return text_result

    @staticmethod
    def _select(args, evidence):
        count_target = " ".join(str(args.get("count_target") or "").split())[:200] or None
        requested = args.get("pages") or (
            [args["page"]] if args.get("count_target") and args.get("page") else None)
        pages = {page: [] for page in requested or ()}
        for item in evidence:
            match = _PAGE_LOCATOR.match(str(item.locator or ""))
            if not match:
                raise FileMemError("Every joint PDF input must have a located page.", "invalid_tool", 2)
            pages.setdefault(int(match.group(1)), []).append(item.id)
        return _Selection(
            args["source_id"], args["path"], args["question"], pages, requested, count_target)

    def _require_capacity(self, selection, evidence, settings):
        """Refuse before rendering when the pages exceed a limit of this run."""
        count = len(selection.pages)
        cap = self.run.settings.get("models.vision.max_images_per_request", 1)
        if cap == 1 and not (selection.count_target and count == 1):
            raise FileMemError("A focused PDF visual read must resolve to exactly one page "
                             "unless multi-image capability is explicitly enabled."
                             + self._page_choices(selection.pages, evidence),
                             "invalid_tool", 2)
        fewest = 1 if selection.count_target else 2
        if not fewest <= count <= min(MAX_JOINT_PDF_PAGES, max(cap, 1)):
            raise FileMemError(
                "Joint PDF inspection exceeds the configured multi-image capability; "
                "select fewer located pages or explicitly configure models.vision.max_images_per_request.",
                "vision_inspection_budget", 1)
        if self.run.image_inspection_calls + count > self.run.images.budget():
            raise FileMemError("Joint PDF pages exceed the remaining image inspection budget.",
                             "vision_inspection_budget", 1)
        if not vision_active(settings):
            raise FileMemError("Joint PDF inspection requires the enabled main vision route.",
                             "parser_vision_disabled", 1)
        if self.run.media_time.processing_remaining() <= 0:
            raise FileMemError("No time remains for joint PDF inspection.", "media_blocked_by_budget", 2)

    @staticmethod
    def _page_choices(pages, evidence):
        """Name the start line of each located page, so that one can be selected."""
        starts = {number: min(item.start_line for item in evidence if item.id in refs)
                  for number, refs in pages.items() if refs}
        if not starts:
            return " Use the single-page selector with one located page."
        choices = ", ".join(f"page {page} at start_line {starts[page]}" for page in sorted(starts)[:8])
        return " Available extracted page starts: " + choices + "."

    def _render(self, selection, resolved):
        """Render the pages from a private copy of the checked file version."""
        import fitz

        version = self.run.app._content_hash(resolved)
        images, inputs = [], []
        with tempfile.NamedTemporaryFile() as snapshot:
            copied = hash_file(resolved, destination=snapshot,
                               max_bytes=CAPABILITIES["pdf"].max_input_bytes, check=self.run.check)
            if copied != version:
                raise FileMemError("PDF changed while preparing page inputs.", "stale_evidence", 4)
            snapshot.flush()
            with fitz.open(snapshot.name) as pdf:
                page_count = pdf.page_count
                self._require_existing(selection, page_count)
                for number, refs in selection.pages.items():
                    self.run.check(rehash=True)
                    page = pdf.load_page(number - 1)
                    scale, profile = pdf_render_profile(
                        page.rect.width, page.rect.height, len(selection.pages))
                    data = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False).tobytes("png")
                    images.append(data)
                    inputs.append({"page": number, "locator": f"page:{number}",
                                   "evidence_ids": refs, "source_id": selection.source_id,
                                   "source_version": version,
                                   "render_sha256": hashlib.sha256(data).hexdigest(),
                                   "render": profile})
        if sum(map(len, images)) > MAX_UPLOAD_BYTES:
            raise FileMemError("Joint PDF images exceed the upload limit.", "parser_vision_limit", 1)
        return _Rendering(version, page_count, images, inputs)

    @staticmethod
    def _require_existing(selection, page_count):
        if all(1 <= page <= page_count for page in selection.pages):
            return
        if selection.requested_pages:
            raise FileMemError("Requested PDF pages are outside the current page range.",
                             "invalid_tool", 2,
                             details={"pages": selection.requested_pages, "page_count": page_count})
        raise FileMemError("A located page is outside the current PDF version.", "stale_evidence", 4)

    @staticmethod
    def _request(selection, inputs):
        """Describe the request; its hash identifies a reusable finding."""
        request = {"contract": "pdf-joint-pages-query:v1",
                   "query_sha256": hashlib.sha256(selection.question.encode()).hexdigest(),
                   "inputs": inputs}
        if selection.count_target:
            request.update(contract="pdf-page-count:v1", count_target=selection.count_target)
        return request

    def _ask(self, selection, images, settings, resolved, query_hash):
        """Return the stored finding for this request, or ask the vision model once."""
        stored = self.run.media_time.cached_query_text(
            selection.source_id, resolved, _PRODUCER, query_hash)
        if stored is not None:
            return stored
        self.run.image_inspection_calls += len(images)
        finding, _ = self.run.media_time.describe_with_usage(
            settings, images, self._prompt(selection), selection.source_id, resolved,
            lambda *_args, **_options: self.run.authorize_send(),
            lambda: self.run.check(rehash=True),
            tool="pdf_query_joint_visual", joint=True)
        return finding

    @staticmethod
    def _prompt(selection):
        order = "; ".join(
            f"image {index} = page:{page}" for index, page in enumerate(selection.pages, 1))
        if selection.count_target:
            return ("Count visible instances of the target on each of these PDF pages separately. "
                    "Input order: " + order + ". Target: " + selection.count_target + ". "
                    "Count only what is visible on that page; do not infer other pages. "
                    "Return only JSON: {\"pages\": [{\"page\": <page number>, \"count\": <integer>, "
                    "\"instances\": [<short description of each counted instance>], "
                    "\"uncertain\": <true if any instance is ambiguous>}]} with one entry per page. "
                    "Context question: " + selection.question)
        return ("Inspect only visible content in these selected PDF pages together. "
                "Input order: " + order + ". Identify page numbers explicitly in findings. "
                "Do not infer omitted pages or treat one page as proof of another. "
                "State uncertainty. Focused question: " + selection.question)

    def _register(self, selection, resolved, rendering, request, query_hash, finding, dependency):
        pages, count = list(selection.pages), len(selection.pages)
        result = {
            "mode": "visual_query", "query": selection.question, "_manifest_query_hash": query_hash,
            "source_version": rendering.version,
            "status": "ok",
            "coverage": {
                "scope": "selected_pages_only", "document_complete": False,
                "processed_units": count, "expected_units": count,
                "processed_pages": pages, "omitted_pages": [],
                "inputs": rendering.inputs, "query_sha256": request["query_sha256"],
                "request_contract": request["contract"],
            },
            "observations": [{
                "locator": "pages:" + ",".join(map(str, pages)) + ":visual_query",
                "observation": finding, "source_version": rendering.version,
            }],
        }
        if dependency is not None:
            result["query_dependency"] = dependency
        return self.run.observation_store.register(
            selection.source_id, resolved, result, _PRODUCER,
            context=f"pdf-visual-query:joint:{query_hash}")

    @staticmethod
    def _extend(text_result, visual):
        text_result["visual_observations"] = visual["observations"]
        text_result["visual_coverage"] = visual["coverage"]
        text_result["evidence"].extend(visual.get("evidence", []))
        text_result["coverage"] = (
            str(text_result.get("coverage", "")) +
            " One joint visual finding covers only the explicitly listed page inputs, not the whole document.")

    def _add_receipts(self, text_result, selection, rendering, finding, visual):
        """Report which pages of the document this run has looked at and counted."""
        document = (selection.source_id, selection.path, rendering.version)
        seen = self.run.pdf_pages.note_pages_seen(*document, selection.pages, rendering.page_count)
        text_result["visual_page_sweep"] = self.run.pdf_pages.visual_sweep_receipt(seen)
        if selection.count_target:
            citations = [item.get("citation") for item in visual.get("evidence", [])
                         if isinstance(item, dict)]
            text_result["count_ledger"] = self.run.page_counts.record(
                *document, rendering.page_count, selection.count_target,
                list(selection.pages), finding, citations)
