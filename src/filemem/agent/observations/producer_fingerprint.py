"""Fingerprints of the code and settings behind a stored observation.

An observation may only be reused when the same implementation, model route
and options would produce it again. The fingerprint holds no source text.
"""

import hashlib
import inspect
import json
from pathlib import Path

from filemem.agent.perception.policy import OBSERVATION_REQUEST_CONTRACTS
from filemem.agent.perception.video.limits import (
    SPARSE_VIDEO_MAX_IMAGE_EDGE,
    SPARSE_VIDEO_MAX_IMAGE_PIXELS,
    SPARSE_VIDEO_MAX_SECONDS,
    VIDEO_REFINEMENT_MAX_IMAGE_PIXELS,
)
from filemem.agent.evidence.source_files import agent_source_files
from filemem.prompts import manifest as prompt_manifest

_AUDIO = ("builtin.asr", "builtin.vad")
_VIDEO = "builtin.vision.portable_video"
_VIDEO_SCREEN = "builtin.vision.portable_video.screen"
_MINERU = ("builtin.mineru.portable", "builtin.office_r2.mineru")
_PAGE_VIEWS = ("builtin.office.visual", "builtin.pdf.visual")
_PORTABLE = (*_AUDIO, _VIDEO, "builtin.document.portable", *_MINERU, *_PAGE_VIEWS)
_VISION_POLICIES = {
    _VIDEO_SCREEN: "video-candidate-screen-v2",
    "builtin.office.visual": "office-visual-pages-v2",
    "builtin.pdf.visual": "pdf-visual-pages-v3",
}


def processing_fingerprint(settings, producer, representation):
    """Hash the producer's code, options, model route and prompts."""
    from filemem.knowledge.evidence.query_contracts import query_contract

    family = query_contract(producer, representation)
    request_contract = OBSERVATION_REQUEST_CONTRACTS.get((producer, representation))
    policy, route = _route(settings, producer, request_contract)
    assets = []
    if family is not None:
        from filemem.knowledge.evidence import observation_queries
        assets.append(_module_asset(observation_queries))
    if producer.startswith(_PORTABLE):
        assets.extend(_portable_assets(producer))
    if family:
        assets.extend(_image_request_assets())
    value = json.dumps({
        **({"query_contract": family} if family else {}),
        **({"request_contract": request_contract} if request_contract else {}),
        "extractor": producer, "representation": representation,
        "policy": policy, "route": route,
        "producer_assets": assets,
        "prompt_assets": _prompt_assets(producer),
    }, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _file_asset(path):
    return {"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _module_asset(module):
    return _file_asset(Path(module.__file__))


def _agent_source_assets():
    return [
        {"name": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for name, path in agent_source_files()
    ]


def _portable_assets(producer):
    """Return the modules that run a portable producer, its own and the adapters."""
    from portable_file_parser.tools import contracts, media, providers, runner

    assets, modules = [], [runner, contracts, media, providers]
    if producer.startswith(_MINERU):
        from portable_file_parser.tools import mineru_runtime
        modules.append(mineru_runtime)
    if producer.startswith(_VIDEO):
        from filemem.ingestion.media import runtime as media_runtime
        from portable_file_parser.tools import frame_decode, frame_text
        modules += [frame_decode, frame_text, media_runtime]
    if producer.startswith((*_AUDIO, _VIDEO, *_MINERU)):
        # Converts audio, dispatches speech recognition, batches frames and
        # identifies pages.
        from filemem.ingestion.portable import media as portable_media
        modules.append(portable_media)
    if producer == _VIDEO_SCREEN:
        # The agent itself samples the frames and checks the mapping.
        assets.extend(_agent_source_assets())
    if producer.startswith(("builtin.asr", _VIDEO)):
        from filemem.runs import media_progress
        modules.append(media_progress)
    if producer.startswith(_AUDIO):
        from filemem.ingestion.speech import local_asr
        from portable_file_parser.tools import audio_staging, local
        modules += [local, audio_staging, local_asr]
        assets.append(_file_asset(Path(local_asr.__file__).parents[1] / "sandbox" / "local_asr_worker.py"))
    if producer.startswith((_VIDEO, *_MINERU)):
        # Owns output limits and the normalization of responses.
        from filemem.providers import vision_gateway
        modules.append(vision_gateway)
    return assets + [_module_asset(module) for module in modules]


def _image_request_assets():
    """Return the code that builds an image request and answers it."""
    from filemem.providers import vision_gateway
    from filemem.files import visual_detail
    from filemem.app.application import Application
    from filemem.ingestion import rich as image_renderer
    from filemem.ingestion.media import image as image_decoder

    methods = (Application.inspect_image, Application._inspect_image_detail, Application._inspect_image)
    return [
        *(_module_asset(module) for module in (
            vision_gateway, visual_detail, image_renderer, image_decoder)),
        *_agent_source_assets(),
        *({"name": method.__qualname__,
           "sha256": hashlib.sha256(inspect.getsource(method).encode()).hexdigest()}
          for method in methods),
    ]


def _prompt_assets(producer):
    if not producer.startswith(("builtin.vision", *_PAGE_VIEWS)):
        return []
    return [item for item in prompt_manifest() if item["id"] == "filemem.vision"]


def _route(settings, producer, request_contract):
    """Return the policy label and the model route with its options."""
    if producer.startswith(_AUDIO):
        return "audio-perception-v2", _audio_route(settings, request_contract)
    if "mineru" in producer:
        return "document-layout-v4", {
            "backend": "mineru",
            "model": settings.get("models.vision.model"),
            "destination": settings.get("models.vision.base_url"),
        }
    route = _vision_route(settings, producer)
    if producer.startswith(_VIDEO):
        route.update(_frame_options())
    if producer == _VIDEO_SCREEN:
        route["max_images_per_request"] = 8
    default = "video-perception-v10" if producer.startswith(_VIDEO) else "filemem-observation-v1"
    return _VISION_POLICIES.get(producer, default), route


def _audio_route(settings, request_contract):
    route = {
        "backend": settings.get("models.asr.backend"),
        "model": settings.get("models.asr.model"),
        "destination": settings.get("models.asr.base_url"),
        "language": settings.get("models.asr.language"),
        "local_threads": settings.get("models.asr.local_threads", 2),
        "vad_model": settings.get("ingestion.audio.vad_model_path"),
        "audio_mode": settings.get("ingestion.audio.mode"),
    }
    if request_contract and settings.get("models.asr.backend") == "builtin":
        from filemem.ingestion.speech.local_asr import ASRPool
        # The key only reads file status; it starts no worker and loads no model.
        route.update({"model": "builtin.whisper-tiny", "destination": "local",
                      "local_pack_identity": ASRPool.key(settings)})
    return route


def _vision_route(settings, producer):
    always_main = (producer.startswith((_VIDEO, "builtin.pdf.visual"))
                   or producer == "builtin.office.visual")
    backend = "main" if always_main else settings.get("models.vision.backend")
    is_main = backend == "main"
    route = {
        "backend": backend,
        "model": settings.get("models.answering.model" if is_main else "models.vision.model"),
        "destination": settings.get(
            "models.answering.base_url" if is_main else "models.vision.base_url"),
        "reasoning_mode": settings.get("models.answering.reasoning_mode", "default"),
        "reasoning_effort": settings.get("models.answering.reasoning_effort"),
        "vision_enabled": settings.get("models.answering.vision"),
        "sampling_mode": settings.get("models.vision.sampling_mode", "provider_default"),
        "max_output_tokens": settings.get("models.vision.max_output_tokens", 4096),
        "detail_mode": settings.get("models.vision.detail_mode", "off"),
        "max_images_per_request": settings.get("models.vision.max_images_per_request", 1),
    }
    if producer == "builtin.pdf.visual":
        # Without a layout model these observations also carry the page's text.
        from filemem.providers.vision_gateway import layout_model_active
        if not layout_model_active(settings):
            route["transcribes_text"] = True
    # Only an explicit setting is part of the route, so that observations made
    # with the inherited effort stay reusable.
    if is_main and settings.get("models.vision.reasoning_effort", "inherit") != "inherit":
        route["vision_reasoning_effort"] = settings["models.vision.reasoning_effort"]
    return route


def _frame_options():
    return {
        "frame_caption_contract": "literal-frame-entries-required:v1",
        "frame_resize_policy": "aspect-area-v2",
        "sparse_max_image_edge": SPARSE_VIDEO_MAX_IMAGE_EDGE,
        "sparse_max_selected_seconds": SPARSE_VIDEO_MAX_SECONDS,
        "frame_pixel_budgets": {
            "sparse": SPARSE_VIDEO_MAX_IMAGE_PIXELS,
            "dense": VIDEO_REFINEMENT_MAX_IMAGE_PIXELS,
            "query": VIDEO_REFINEMENT_MAX_IMAGE_PIXELS,
            "candidate_screen": SPARSE_VIDEO_MAX_IMAGE_PIXELS,
        },
    }
