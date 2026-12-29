"""What makes a stored observation reusable: producer, settings and request."""

import hashlib
import json
import re

from filemem.agent.observations import producer_fingerprint
from filemem.agent.perception.policy import OBSERVATION_REQUEST_CONTRACTS
from filemem.agent.service import RunService
from filemem.prompts import manifest as prompt_manifest


class ObservationIdentity(RunService):
    """What makes a stored observation reusable: producer, settings and request."""

    def run_fingerprint(self, extractor, representation):
        return producer_fingerprint.processing_fingerprint(self.run.settings, extractor, representation)

    @staticmethod
    def evidence_id(source_id, resolved, version, extractor, identity_context,
                                 processing_fingerprint, locator):
        """Deterministic canonical unit ID; journals predict it before dispatch."""
        return "obs:" + hashlib.sha256(
            f"{source_id}\0{resolved}\0{version}\0{extractor}\0{identity_context}\0{processing_fingerprint}\0{locator}".encode()
        ).hexdigest()

    def producer_identity(self, extractor, representation, processing_fingerprint):
        """Return explicit, content-free identity metadata for perception output."""
        if extractor.startswith("builtin.asr"):
            model = ("builtin.whisper-tiny" if self.run.settings.get("models.asr.backend") == "builtin"
                     else self.run.settings.get("models.asr.model"))
        elif extractor.startswith("builtin.vad"):
            # VAD has no ASR request contract; preserve its existing metadata.
            model = self.run.settings.get("models.asr.model") or self.run.settings.get("models.asr.backend")
        elif "mineru" in extractor:
            model = self.run.settings.get("models.vision.model")
        elif extractor.startswith("builtin.vision.portable_video"):
            # Video frames always use the main VLM; MinerU is document
            # only even when its ID remains configured under models.vision.
            model = self.run.settings.get("models.answering.model")
        else:
            forced_main = extractor.startswith("builtin.pdf.visual") or extractor == "builtin.office.visual"
            if forced_main or self.run.settings.get("models.vision.backend") == "main":
                model = self.run.settings.get("models.answering.model")
            else:
                model = self.run.settings.get("models.vision.model")
        prompt_sha256 = None
        if extractor.startswith(("builtin.vision", "builtin.office.visual", "builtin.pdf.visual")):
            prompt_sha256 = next((
                item["sha256"] for item in prompt_manifest()
                if item["id"] == "filemem.vision"
            ), None)
        request_contract = OBSERVATION_REQUEST_CONTRACTS.get((extractor, representation))
        if request_contract:
            audio = extractor.startswith("builtin.asr")
            backend = self.run.settings.get("models.asr.backend") if audio else "mineru"
            destination = ("local" if audio and backend == "builtin"
                           else self.run.settings.get("models.asr.base_url" if audio
                                                  else "models.vision.base_url"))
            if (isinstance(model, str) and model.strip()
                    and isinstance(destination, str) and destination.strip()
                    and (not audio or backend in {"builtin", "api"})
                    and isinstance(processing_fingerprint, str)
                    and re.fullmatch(r"[0-9a-f]{64}", processing_fingerprint)):
                # No answering prompt exists for these routes. Bind a distinct
                # versioned request contract, actual declared provider/model and
                # processing identity instead of an invented generic prompt.
                request = {"schema": "filemem-observation-request-contract/1",
                           "contract": request_contract, "producer_id": extractor,
                           "representation_id": representation, "model_id": model,
                           "backend": backend, "destination": destination,
                           "producer_fingerprint": processing_fingerprint}
                prompt_sha256 = hashlib.sha256(json.dumps(
                    request, sort_keys=True, ensure_ascii=False,
                    separators=(",", ":"),
                ).encode()).hexdigest()
        from filemem.knowledge.evidence.query_contracts import query_contract
        return {
            "query_contract": query_contract(extractor, representation) or "query_agnostic",
            "producer_id": extractor,
            # This fingerprint binds implementation, configured model route,
            # representation and packaged prompt identity. It is deliberately
            # not called a model version or an empirical certificate.
            "producer_fingerprint": processing_fingerprint,
            "representation_id": str(representation or "unspecified"),
            "model_id": model,
            "prompt_sha256": prompt_sha256,
            **({"request_contract": request_contract} if request_contract else {}),
        }
