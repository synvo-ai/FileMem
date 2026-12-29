"""Image inspection through the vision gateway."""

import json
import stat
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from filemem.agent.observations.producer_fingerprint import processing_fingerprint
from filemem.errors import FileMemError
from filemem.files.filesystem_tools import identity, safe_stat
from filemem.ingestion import IMAGE_SUFFIXES, eml_attachment
from filemem.ingestion.rich import render_pdf_page
from filemem.ingestion.media.image import probe as probe_image, crop_region
from filemem.prompts import content as prompt_content, load as prompt_load
from filemem.providers.vision_gateway import MAX_UPLOAD_BYTES
from filemem.providers.runtime import is_local
from filemem.core.security import hash_file, MAX_PDF_BYTES
from filemem.app.limits import (
    MAX_IMAGE_BYTES,
    MAX_IMAGE_OBSERVATIONS,
    MAX_IMAGE_PIXELS,
)
from filemem.app.support import digest


class ImageUseCases:
    """Image inspection through the vision gateway."""

    def inspect_image(
        self,
        source_id: str,
        path: str = ".",
        question: str | None = None,
        page: int | None = None,
        region=None,
        regions=None,
        attachment: str | None = None,
    ):
        """Inspect an image through the normal application access boundary."""
        self._require_escalation_enabled()
        from filemem.files.visual_detail import enabled
        if (page is None and region is None and regions is None and attachment is None
                and enabled(self.config(), question)):
            return self._inspect_image_detail(source_id, path, question)
        return self._inspect_image(source_id, path, question, page, region, regions, attachment)

    def _inspect_image_detail(self, source_id, path, question, *, _check=None, _deadline=None):
        """One navigation send and at most one detail send in the SAME deadline."""
        self._require_escalation_enabled()
        from filemem.files import visual_detail as detail
        if not isinstance(question, str) or not question.strip() or len(question) > 2000 or "\x00" in question:
            raise FileMemError("Image question must be a short string.", "invalid_tool", 2)
        settings = self.config()
        if settings.get("models.vision.backend") not in {"main", "api"}:
            raise FileMemError("Table detail requires an explicitly configured chat vision backend.",
                             "parser_vision_setup", 6)
        pinned = {k: v for k, v in settings.items() if k.startswith(("models.vision.", "models.answering."))}
        deadline = min(time.monotonic() + detail.MAX_SECONDS,
                       time.monotonic() + settings.get("models.vision.timeout_sec", 300),
                       _deadline if _deadline is not None else float("inf"))

        def control():
            if _check is not None:
                _check()
            if time.monotonic() >= deadline:
                raise FileMemError("Shared table inspection budget exhausted.", "media_budget_exhausted", 1)
            live = self.config()
            with self.lock:
                self._authorize_vision(source_id, live)
            if any(live.get(k) != v for k, v in pinned.items()):
                raise FileMemError("Vision configuration changed during table inspection.", "state_changed", 4)

        control()
        overrides = {"_response_format": detail.LOCATOR_FORMAT,
                     "_vision_max_output_tokens": min(detail.LOCATOR_TOKENS,
                                                       settings.get("models.vision.max_output_tokens", 4096))}
        if settings.get("models.answering.reasoning_mode") == "chat_template":
            overrides["models.answering.reasoning_effort"] = "off"
            overrides["models.vision.reasoning_effort"] = "off"
        located = self._inspect_image(
            source_id, path, "table-locator:" + digest(question),
            _check=control, _deadline=min(deadline, time.monotonic() + detail.LOCATOR_SECONDS),
            _settings_overrides=overrides, _prompt_override=detail.LOCATOR_PROMPT + question,
            _normalize_orientation=True)
        region = detail.parse_region(located["observation"])
        control()
        observed = self._inspect_image(
            source_id, path, question, region=region, _check=control, _deadline=deadline,
            _expected_version=located["source_version"], _normalize_orientation=True)
        control()
        return {"source_id": source_id, "path": observed["path"], "mode": "image_table_detail",
                "status": "ok", "query": question, "observations": [observed],
                "navigation": {"region": observed["region"], "presented_region": region,
                               "cached": located["cached"],
                               "contract": "table-region-locator:v1"},
                "coverage": {"processed_units": 1, "expected_units": 1, "exhaustive": False,
                             "boundary": "One source-located table region (or whole image for a null locator). "
                             "Navigation JSON is not evidence; this selected input does not establish "
                             "absence, exhaustive coverage or exact whole-image totals."}}

    def _inspect_image(
        self, source_id, path=".", question=None, page=None, region=None,
        regions=None, attachment=None, *, _check=None, _deadline=None,
        _settings_overrides=None, _prompt_override=None, _expected_version=None,
        _normalize_orientation=False,
    ):
        """Bounded image vision observation for one permitted image or PDF page.

        Sends the whole image, or one PDF page rendered in the isolated parser
        worker, to the configured vision backend and returns a model observation
        with the native ``image`` or ``page:N`` locator. A bounded ``regions``
        request repeats the guarded operation for up to four caller-selected
        crops and returns one observation per region locator. It never returns raw
        file content as a citation, reads only a bounded snapshot, and rechecks
        access, identity and content hash around the single billable request. No
        automatic retry: re-running may duplicate provider charges.
        """
        self._require_escalation_enabled()
        def control():
            if _check is not None:
                _check()
            if _deadline is not None and time.monotonic() >= _deadline:
                raise FileMemError("Image parent time budget exhausted.", "budget_exhausted", 1)

        control()
        if question is not None and (
            not isinstance(question, str)
            or len(question) > 2000
            or "\x00" in question
        ):
            raise FileMemError(
                "Image question must be a short single-line string.", "invalid_tool", 2
            )
        from filemem.knowledge.evidence.observation_queries import query_dependency
        dependency = query_dependency(question) if _prompt_override is None else None
        if dependency is not None:
            question = dependency["effective_query"]
        if regions is not None:
            if region is not None or not isinstance(regions, list) or not 1 <= len(regions) <= 4:
                raise FileMemError(
                    "Image regions must contain 1–4 normalized boxes and cannot be combined with region.",
                    "invalid_tool",
                    2,
                )
            from filemem.providers.vision_gateway import normalize_region
            normalized_regions = [normalize_region(item) for item in regions]
            if any(item is None for item in normalized_regions):
                raise FileMemError("Image regions must be non-empty normalized boxes.", "invalid_tool", 2)
            observations = [
                (self.inspect_image(source_id, path, question, page, region=item, attachment=attachment)
                 if _check is None and _deadline is None else
                 self._inspect_image(source_id, path, question, page, region=item,
                                     attachment=attachment, _check=_check, _deadline=_deadline))
                for item in normalized_regions
            ]
            control()
            return {
                "source_id": source_id,
                "source_version": observations[0].get("source_version"),
                **({"query_dependency": dependency} if dependency else {}),
                "path": observations[0]["path"],
                "media_type": observations[0]["media_type"],
                "observations": observations,
                "coverage": (
                    f"Processed {len(observations)} of {len(normalized_regions)} requested image regions. "
                    "Each observation is bounded to its normalized crop; omitted regions are not implied inspected."
                ),
            }
        if region is not None:
            from filemem.providers.vision_gateway import normalize_region
            region = normalize_region(region)
            if region is None or region[0] == region[2] or region[1] == region[3]:
                raise FileMemError("Image region must be a non-empty normalized box.", "invalid_tool", 2)
        source = self._source(source_id)
        scoped = self._scoped_paths(source, [path])
        if not scoped or len(scoped) != 1:
            raise FileMemError(
                "Image inspection requires one source-relative image path.",
                "invalid_tool",
                2,
            )
        target = scoped[0]
        is_pdf = target.suffix.lower() == ".pdf"
        is_eml_attachment = target.suffix.lower() == ".eml" and attachment is not None
        if not is_pdf and not is_eml_attachment and target.suffix.lower() not in IMAGE_SUFFIXES:
            raise FileMemError(
                "Image inspection requires a supported image, PDF page or EML image attachment.",
                "invalid_tool",
                2,
            )
        if target.suffix.lower() == ".eml" and not attachment:
            raise FileMemError(
                "An EML image attachment locator is required.", "invalid_tool", 2
            )
        if target.suffix.lower() != ".eml" and attachment is not None:
            raise FileMemError(
                "Attachment locator is only valid for EML image inspection.",
                "invalid_tool", 2,
            )
        if is_pdf != (page is not None) or (
            page is not None and (type(page) is not int or not 1 <= page <= 1000)
        ):
            raise FileMemError(
                "A PDF requires page 1–1000; images do not accept page.",
                "invalid_tool",
                2,
            )
        max_bytes = MAX_PDF_BYTES if is_pdf else (16 * 1024 * 1024 if is_eml_attachment else MAX_IMAGE_BYTES)
        try:
            info = safe_stat(target)
        except OSError as exc:
            raise FileMemError("Image is unavailable.", "invalid_tool", 2) from exc
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise FileMemError(
                "Image inspection requires a single regular, non-linked file.",
                "invalid_tool",
                2,
            )
        with self.lock:
            settings = self.store.settings()
            if _settings_overrides:
                if set(_settings_overrides) - {"_response_format", "_vision_max_output_tokens",
                                               "models.answering.reasoning_effort",
                                               "models.vision.reasoning_effort"}:
                    raise FileMemError("Invalid internal image request override.", "invalid_tool", 2)
                if any(key in _settings_overrides
                       and (settings.get("models.answering.reasoning_mode") != "chat_template"
                            or _settings_overrides[key] != "off")
                       for key in ("models.answering.reasoning_effort", "models.vision.reasoning_effort")):
                    raise FileMemError("Invalid internal image reasoning override.", "invalid_tool", 2)
                settings = {**settings, **_settings_overrides}
            self._authorize_vision(source_id, settings)
            # Existing vision grants were approved for image files only.
            if is_pdf and not is_local(self._vision_destination(settings)[0]):
                raise FileMemError(
                    "PDF page inspection requires a local or loopback vision endpoint; "
                    "image grants do not cover rendered PDF pages.",
                    "parser_vision_approval_required",
                    4,
                )
        control()
        with tempfile.TemporaryFile() as snapshot:
            content_hash = hash_file(target, destination=snapshot, max_bytes=max_bytes, check=control)
            if _expected_version is not None and content_hash != _expected_version:
                raise FileMemError("Image source changed between inspection stages.", "state_changed", 4)
            snapshot.flush()
            snapshot.seek(0)
            if is_pdf:
                _, data, _ = self.provider_work(render_pdf_page, snapshot, page,
                    **({"_deadline": _deadline} if _deadline is not None else {}))
            elif is_eml_attachment:
                try:
                    extracted = eml_attachment(snapshot.read(max_bytes), attachment)
                except (ValueError, TypeError) as exc:
                    raise FileMemError(
                        "EML attachment is unavailable or not a supported image.",
                        "invalid_tool", 2,
                    ) from exc
                data = extracted["data"]
            else:
                data = snapshot.read(MAX_IMAGE_BYTES)
        probed = probe_image(data)
        if probed["format"] is None:
            raise FileMemError("Unrecognized image container.", "invalid_tool", 2)
        if (
            probed["width"]
            and probed["height"]
            and probed["width"] * probed["height"] > MAX_IMAGE_PIXELS
        ):
            raise FileMemError(
                "Image exceeds the vision pixel limit.", "parser_vision_limit", 1
            )
        transform = None
        native_region = region
        if _normalize_orientation:
            from filemem.ingestion.media.image import oriented_input, original_region
            control()
            try:
                data, transform = oriented_input(data)
                native_region = original_region(region, transform["source_orientation"])
            except (ImportError, ValueError, RuntimeError, OSError) as exc:
                raise FileMemError("Image orientation could not be normalized.", "parser_vision_setup", 6) from exc
            control()
            if len(data) > MAX_UPLOAD_BYTES:
                raise FileMemError("Oriented image exceeds the vision upload limit.", "parser_vision_limit", 1)
            probed = probe_image(data)
        whole_size = (probed["width"], probed["height"])
        if region is not None:
            try:
                data = crop_region(data, region)
            except (RuntimeError, ValueError, OSError) as exc:
                raise FileMemError("Image region could not be decoded.", "parser_vision_setup", 6) from exc
            probed = probe_image(data)
            if len(data) > MAX_UPLOAD_BYTES:
                raise FileMemError("Image region exceeds the vision upload limit.", "parser_vision_limit", 1)
        prompt = _prompt_override if _prompt_override is not None else prompt_content("vision")
        if question and _prompt_override is None:
            prompt = f"{prompt}\n\nAnswer this question about the image: {question}"
        prompt_version = prompt_load("vision")["version"]
        observation_endpoint, observation_model = self._vision_destination(settings)
        # Match the cache/provenance identity to the route that will actually
        # process the image. For `main`, the optional models.vision.model may
        # still name MinerU for the separate PDF parse route.
        model = observation_model
        locator = (f"page:{page}" if is_pdf else (f"attachment:{attachment}" if is_eml_attachment else "image")) + (
            f"/region:{','.join(f'{v:.6f}' for v in native_region)}" if native_region else ""
        )
        # Question-specific observations must not collide with the reusable,
        # query-agnostic caption. Keep the public locator stable while adding a
        # content-derived cache discriminator for the DB lookup.
        cache_locator = locator
        if question is not None:
            cache_locator = f"{locator}/question:{digest(question.strip())}"
        from filemem.providers.vision_gateway import image_request_profile
        request_profile = image_request_profile(settings, prompt)
        if _normalize_orientation:
            request_profile["presentation_transform"] = "exif-oriented-pixels:v1"
        if region is not None:
            request_profile["region_bbox_frame"] = "whole-image:v1"
        # The strongest native image code binding also protects queryless
        # captions. Actual question/locus remain separate keys; this cache
        # discriminator is not a claim or certificate identity.
        request_profile["processing_fingerprint"] = processing_fingerprint(
            settings, "builtin.vision.inspect", "image_query")
        cache_locator += "/request:v2:" + digest(json.dumps(
            request_profile, sort_keys=True, separators=(",", ":")))
        region_key = json.dumps(region, separators=(",", ":")) if region else ""
        try:
            relative = target.relative_to(Path(source["root"])).as_posix()
        except ValueError:
            relative = str(target)

        def check():
            control()
            with self.lock:
                if not self._allowed(target, self._source(source_id)):
                    raise FileMemError("Image access was revoked.", "permission_denied", 4)

        @contextmanager
        def authorize(started):
            control()
            with self.lock:
                if not self._allowed(
                    target, self._source(source_id)
                ) or identity(safe_stat(target)) != identity(info):
                    raise FileMemError(
                        "Image source changed or was denied.", "permission_denied", 4
                    )
                if started and (
                    hash_file(target, max_bytes=max_bytes, check=control) != content_hash
                ):
                    raise FileMemError("Image changed before upload.", "state_changed", 4)
                yield

        with authorize(False):
            pass
        with self.lock, self.store.db:
            cached = self.store.db.execute(
                    "SELECT observation, blocks, media_type, width, height FROM image_observations "
                    "WHERE source_id=? AND path=? AND version=? AND model=? "
                    "AND prompt_version=? AND locator=? AND region=?",
                    (
                        source_id, str(target), content_hash, str(model),
                        prompt_version, cache_locator, region_key,
                    ),
                ).fetchone()
            self.store.db.execute(
                "DELETE FROM image_observations WHERE source_id=? AND path=? AND version<>?",
                (source_id, str(target), content_hash),
            )
        if cached is not None:
            if not isinstance(cached["observation"], str) or not cached["observation"].strip():
                raise FileMemError(
                    "Cached image extraction contains no usable content. No automatic retry.",
                    "parser_vision_provider", 1, details={"failure_kind": "no_content"},
                )
            try:
                blocks = json.loads(cached["blocks"])
            except (TypeError, ValueError):
                blocks = []
            with authorize(True):
                pass
            check()
            return {
                    "source_id": source_id,
                    "source_version": content_hash,
                    "path": relative,
                    "media_type": cached["media_type"],
                    "width": cached["width"],
                    "height": cached["height"],
                    "locator": locator,
                    "region": native_region,
                    **({"transform": transform, "presented_region": region} if transform else {}),
                    "observation_kind": "vlm_description",
                    "model": model,
                    "observation": cached["observation"],
                    "blocks": blocks if isinstance(blocks, list) else [],
                    "cached": True,
                    **({"query_dependency": dependency} if dependency else {}),
                "coverage": "Bounded image observation reused for the same file version and effective request profile, prompt, locator and question key. A model-generated description is not source text or proof of full image content.",
            }
        # Trusted per-call control is never persisted in managed settings or
        # accepted through the public/RPC signature.
        settings = {**settings, **({"_vision_deadline": _deadline} if _deadline is not None else {})}
        check()
        observation_usage = {}
        observation_started = time.monotonic()
        text = None
        recorder = self._processing_usage_recorder("vision", source_id, target, settings,
            detail={"stage": "query", "tool": "inspect_image"})
        try:
            with recorder.attempt(observation_usage, inputs=[data], prompt=prompt):
                text, blocks = self.provider_work(self.vision_gateway.describe,
                    settings, data, probed["media_type"], prompt, authorize, check, observation_usage)
        finally:
            recorder(
                started_at=observation_started,
                duration_ms=(time.monotonic() - observation_started) * 1000,
                request_bytes=len(data),
                response_bytes=(len(text) if isinstance(text, str) else None),
                usage=observation_usage,
                detail={"tool": "inspect_image", "finish_reason": observation_usage.get("finish_reason")},
            )
        observation = text.strip() if isinstance(text, str) else ""
        if not observation:
            observation = "\n".join(
                block["text"]
                for block in blocks
                if isinstance(block, dict) and isinstance(block.get("text"), str)
            ).strip()
        if not observation:
            raise FileMemError(
                "Image extraction returned no usable content. No automatic retry.",
                "parser_vision_provider", 1, details={"failure_kind": "no_content"},
            )
        normalized_blocks = [dict(block) for block in blocks]
        if region is not None:
            # Providers see only the crop, so their boxes are crop-relative.
            # Publish them in the frame of the image that was cropped.
            from filemem.ingestion.media.image import map_crop_bbox
            for block in normalized_blocks:
                box = block.get("bbox")
                if box is None:
                    continue
                if not all(whole_size):
                    block.pop("bbox")
                    continue
                block["bbox"] = map_crop_bbox(box, whole_size[0], whole_size[1], region)
                block["bbox_frame"] = "presented_image" if transform else "image"
        check()
        with authorize(True), self.lock, self.store.db:
                self.store.db.execute(
                    "INSERT OR REPLACE INTO image_observations "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        digest(
                            f"image:{source_id}:{target}:{content_hash}:{model}:"
                            f"{prompt_version}:{cache_locator}:{region_key}"
                        ),
                        source_id, str(target), content_hash, str(model),
                        prompt_version, cache_locator, region_key, observation,
                        json.dumps(normalized_blocks, ensure_ascii=False),
                        probed["media_type"], probed["width"], probed["height"], time.time(),
                    ),
                )
                self.store.db.execute(
                    "DELETE FROM image_observations WHERE id IN ("
                    "SELECT id FROM image_observations WHERE source_id=? AND path=? "
                    "AND version=? AND model=? AND prompt_version=? "
                    "ORDER BY created_at DESC LIMIT -1 OFFSET ?)",
                    (source_id, str(target), content_hash, str(model), prompt_version, MAX_IMAGE_OBSERVATIONS),
                )
                control()
        check()
        return {
            "source_id": source_id,
            "source_version": content_hash,
            "path": relative,
            "media_type": probed["media_type"],
            "width": probed["width"],
            "height": probed["height"],
            "locator": locator,
            "region": native_region,
            **({"transform": transform, "presented_region": region} if transform else {}),
            "observation_kind": "vlm_description",
            "model": model,
            "observation": observation,
            "blocks": normalized_blocks,
            "cached": False,
            **({"query_dependency": dependency} if dependency else {}),
            "coverage": "Bounded single-image model observation from the configured vision backend. A model-generated description is not source text, not an owner assertion and not proof of the image's full content; only the whole image, one normalized crop, or one rendered PDF page was sent and no raw file content is returned as a citation.",
        }
