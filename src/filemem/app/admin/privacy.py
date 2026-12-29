"""Provider-disclosure authorization for answering, vision and audio."""

import json
from filemem.errors import FileMemError
from filemem.providers.vision_gateway import vision_active
from filemem.providers.runtime import is_local


class PrivacyUseCases:
    """Provider-disclosure authorization for answering, vision and audio."""

    def _authorize_disclosure(self, settings, lineage, uses_memory):
        """Shared owner egress gate. Caller holds the policy lock."""
        url = settings["models.answering.base_url"]
        if is_local(url):
            return
        if settings.get("approval.queries") != url:
            raise FileMemError(
                "Remote query disclosure is not approved. Use filemem privacy approve queries.",
                "permission_denied",
                4,
                permission_request={
                    "kind": "disclosure",
                    "subject": "queries",
                    "destination": url,
                },
            )
        if uses_memory and settings.get("approval.memories") != url:
            raise FileMemError(
                "Remote memory disclosure is not approved. Use filemem privacy approve memories.",
                "permission_denied",
                4,
                permission_request={
                    "kind": "disclosure",
                    "subject": "memories",
                    "destination": url,
                },
            )
        blocked = sorted(
            {
                e.source_id
                for e in lineage
                if self._source(e.source_id)["cloud_url"] != url
            }
        )
        if blocked:
            raise FileMemError(
                "Evidence sources lack disclosure approval for "
                + url
                + ":\n"
                + "\n".join(
                    self._source(s)["root"] + "\n  /approve " + s for s in blocked
                )
                + "\nReview /privacy before approving. No evidence was sent.",
                "permission_denied",
                4,
                permission_request={
                    "kind": "disclosure",
                    "subject": blocked[0],
                    "destination": url,
                    "source_path": self._source(blocked[0])["root"],
                },
            )

    def _authorize_audio(self, source_id, settings):
        if settings["models.asr.backend"] == "off":
            raise FileMemError("ASR is off.", "parser_audio_disabled", 6)
        if settings["models.asr.backend"] == "builtin":
            return
        if not settings["models.asr.model"]:
            raise FileMemError("Configure models.asr.model first.", "parser_audio_setup", 6)
        grant = self.store.db.execute("SELECT destination, model FROM audio_grants WHERE source_id=?", (source_id,)).fetchone()
        if grant is None or tuple(grant) != (settings["models.asr.base_url"], settings["models.asr.model"]):
            raise FileMemError(
                "Raw-audio ASR approval required, including for loopback. Use filemem privacy approve-asr SOURCE_ID, then explicitly reindex.",
                "parser_asr_approval_required", 4,
            )

    def audio_privacy(self, source_id: str | None = None, approve: bool = False,
                      revoke: bool = False, expected_destination: str | None = None,
                      expected_model: str | None = None):
        with self.lock, self.store.db:
            settings = self.store.settings()
            destination, model = settings["models.asr.base_url"], settings["models.asr.model"]
            if approve and revoke:
                raise FileMemError("Choose approve or revoke, not both.")
            if approve or revoke:
                source = self._source(source_id)
                if approve:
                    if settings["models.asr.backend"] != "api":
                        raise FileMemError("ASR disclosure approval applies only to the API backend.")
                    if not source["active"] or not model:
                        raise FileMemError("Active source and configured ASR model required.")
                    if (expected_destination, expected_model) != (destination, model):
                        raise FileMemError("ASR destination/model changed; review again.", "state_changed", 4)
                    self.store.db.execute("INSERT OR REPLACE INTO audio_grants VALUES(?, ?, ?)", (source_id, destination, model))
                else:
                    self.store.db.execute("DELETE FROM audio_grants WHERE source_id=?", (source_id,))
                self._changed()
            return {"purpose": "asr", "data_class": "raw_audio", "endpoint": destination, "model": model,
                    "mode": settings["ingestion.audio.mode"], "backend": settings["models.asr.backend"], "grants": self._rows("SELECT * FROM audio_grants"),
                    "warning": "Grants cover detected speech clips from eligible WAV files under this source, including future files. Reindexing may incur repeated charges. Loopback proxies may forward data."}

    def _vision_destination(self, settings):
        backend = settings["models.vision.backend"]
        if backend == "main":
            return (
                settings["models.answering.base_url"],
                settings["models.answering.model"],
            )
        if backend == "mineru":
            return (
                settings["models.vision.base_url"],
                settings["models.vision.model"] or "mineru",
            )
        return settings["models.vision.base_url"], settings["models.vision.model"]

    def _authorize_vision(self, source_id, settings):
        if not vision_active(settings):
            raise FileMemError(
                "Vision processing is off; configure models.vision.backend.",
                "parser_vision_disabled",
                6,
            )
        endpoint, model = self._vision_destination(settings)
        if is_local(endpoint):
            return
        grant = self.store.db.execute(
            "SELECT destination, model FROM vision_grants WHERE source_id=?",
            (source_id,),
        ).fetchone()
        if grant is None or tuple(grant) != (endpoint, model):
            raise FileMemError(
                "Image disclosure approval required for a non-local vision endpoint. "
                "Use filemem privacy approve-vision SOURCE_ID, then explicitly reindex.",
                "parser_vision_approval_required",
                4,
            )

    def vision_privacy(self, source_id=None, approve=False, revoke=False,
                       expected_destination=None, expected_model=None):
        with self.lock, self.store.db:
            settings = self.store.settings()
            destination, model = self._vision_destination(settings)
            if approve and revoke:
                raise FileMemError("Choose approve or revoke, not both.")
            if approve or revoke:
                source = self._source(source_id)
                if approve:
                    if not vision_active(settings):
                        raise FileMemError("Configure an active vision backend first.", "parser_vision_setup", 6)
                    if not source["active"]:
                        raise FileMemError("Active source required.", "permission_denied", 4)
                    if (expected_destination, expected_model) != (destination, model):
                        raise FileMemError("Vision destination/model changed; review again.", "state_changed", 4)
                    self.store.db.execute("INSERT OR REPLACE INTO vision_grants VALUES(?, ?, ?)", (source_id, destination, model))
                else:
                    self.store.db.execute("DELETE FROM vision_grants WHERE source_id=?", (source_id,))
                    self.store.db.execute("DELETE FROM image_observations WHERE source_id=?", (source_id,))
                    self.store.db.execute("DELETE FROM video_observations WHERE source_id=?", (source_id,))
                    self.store.db.execute("DELETE FROM video_memory_nodes WHERE source_id=?", (source_id,))
                self._changed()
            return {
                "purpose": "vision",
                "data_class": "image_bytes",
                "endpoint": destination,
                "model": model,
                "backend": settings["models.vision.backend"],
                "grants": self._rows("SELECT * FROM vision_grants"),
                "warning": "Grants cover image uploads from eligible JPEG/PNG/WebP files under this source, including future files. Reindexing or repeated inspection may incur repeated charges. Loopback endpoints need no grant.",
            }

    def privacy(
        self,
        approve: str | None = None,
        local_only: bool = False,
        expected_destination: str | None = None,
    ):
        with self.lock, self.store.db:
            settings = self.store.settings()
            url = settings["models.answering.base_url"]
            if (
                approve
                and expected_destination is not None
                and expected_destination != url
            ):
                raise FileMemError(
                    "Model destination changed since confirmation. Review /privacy and approve again.",
                    "state_changed",
                    4,
                )
            if local_only:
                self.store.db.execute("DELETE FROM audio_grants")
                self.store.db.execute("DELETE FROM vision_grants")
                self.store.db.execute("DELETE FROM evidence_sets")
                self.store.db.execute("DELETE FROM video_observations")
                self.store.db.execute("DELETE FROM video_memory_nodes")
                self.store.db.execute("DELETE FROM image_observations")
                self.store.db.execute("UPDATE sources SET cloud_url=NULL")
                self.store.db.execute(
                    "DELETE FROM settings WHERE key LIKE 'approval.%'"
                )
                self._changed()
            if approve:
                if is_local(url):
                    raise FileMemError(
                        "The selected connection is loopback; no remote disclosure grant is needed."
                    )
                if approve in {"queries", "memories"}:
                    self.store.db.execute(
                        "INSERT OR REPLACE INTO settings VALUES(?, ?)",
                        ("approval." + approve, json.dumps(url)),
                    )
                else:
                    source = self._source(approve)
                    if not source["active"]:
                        raise FileMemError("Cannot approve a detached source.")
                    self.store.db.execute(
                        "UPDATE sources SET cloud_url=? WHERE id=?", (url, approve)
                    )
                self._changed()
            return {
                "endpoint": url,
                "audio": self.audio_privacy(),
                "local_connection": is_local(url),
                "approvals": {
                    k: v
                    for k, v in self.store.settings().items()
                    if k.startswith("approval.")
                },
                "sources": [
                    {
                        "id": s["id"],
                        "root": s["root"],
                        "active": bool(s["active"]),
                        "approved_destination": s["cloud_url"],
                    }
                    for s in self.sources()
                ],
                "retention": {
                    "new_session_mode": self.store.settings()["sessions.mode"],
                    "retained_days": self.store.settings()["sessions.retention_days"],
                    "note": "Tool-agent chats can opt into saved history/results. Source index and explicit memories persist independently. Data/access mutations invalidate saved chats; content remains until expiry/deletion.",
                },
                "warning": "Local proxies may forward data. State is not encrypted by FileMem.",
            }
