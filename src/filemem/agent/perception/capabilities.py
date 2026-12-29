"""Which media runtimes are available to this run."""

from filemem.agent.service import RunService


class MediaCapabilities(RunService):
    """Which media runtimes are available to this run."""

    def available(self):
        """Local configuration/runtime facts, not a grant or endpoint health probe."""
        backend = self.run.settings.get("models.asr.backend", "off")
        audio = {"backend": backend, "state": "disabled"}
        if backend == "builtin":
            pool = self.run.app.asr_pool
            with pool.condition:
                workers = [worker for _, worker in pool.idle] + list(pool.active)
                ready = sum(getattr(worker, "process", None) is not None
                            and worker.process.poll() is None for worker in workers)
                state = pool.warmup_status["state"]
                if state == "ready" and not ready:
                    state = "lazy_not_loaded"
                audio.update(state=("ready" if ready else state),
                             resident_workers=ready,
                             max_workers=self.run.settings.get("models.asr.local_workers", 2))
                if "code" in pool.warmup_status:
                    audio["code"] = pool.warmup_status["code"]
        elif backend == "api":
            audio["state"] = "configured_not_probed"
        return {
            "asr": audio, "permission_checked_per_operation": True,
            "guidance": (
                "Use metadata/extracted text for file dates, duration, stored tags and paths; "
                "these do not require ASR or visual inference. Stored genre tags are not "
                "audio classification. Speech claims require a transcript, not a filename. "
                "Video candidate screens are sampled navigation, not full temporal coverage. "
                "ASR state is a snapshot, not a permission grant or proof an API is reachable."
            ),
        }
