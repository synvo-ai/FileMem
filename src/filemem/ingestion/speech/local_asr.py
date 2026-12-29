"""Supervised local ASR workers, bounded application pool and pinned model setup."""

import base64
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
import tempfile
import time
import threading
import hashlib
import importlib.util
import copy
from collections import OrderedDict
from contextlib import contextmanager, ExitStack, nullcontext

from filemem.errors import FileMemError


def model_path(settings):
    override = settings["models.asr.local_model_path"]
    if override:
        return override
    cache = Path(os.environ.get("XDG_CACHE_HOME", ""))
    if not cache.is_absolute():
        cache = Path.home() / ".cache"
    base = cache / "filemem" / "models" / "whisper-tiny"
    preferred = base / "onnx-community-ff4177021cc4"
    legacy = base / "xenova-hybrid-v1"
    # Preserve an existing legacy cache; never download or silently overwrite it.
    return str(legacy if legacy.is_dir() and not preferred.exists() else preferred)


class LocalASR:
    def __init__(self, settings, check):
        self.root = model_path(settings)
        self.download = not settings["models.asr.local_model_path"] and Path(self.root).name != "xenova-hybrid-v1"
        self.language = settings["models.asr.language"]
        self.threads = int(settings.get("models.asr.local_threads", 2))
        self.beam_size = settings.get("models.asr.local_beam_size", 1)
        if type(self.beam_size) is not int or not 1 <= self.beam_size <= 4:
            raise FileMemError("Local ASR beam size must be an integer from 1 to 4.", "parser_audio_setup", 6)
        self.check = check
        self.process = self.working = None
        self.calls = 0
        self.provenance = None

    def __enter__(self):
        if sys.platform != "linux":
            raise FileMemError("Builtin ASR requires Linux and the audio extra.", "parser_audio_setup", 6)
        self.check()
        if importlib.util.find_spec("onnxruntime") is None:
            raise FileMemError("Speech recognition is not installed; install the audio extra.", "parser_audio_setup", 6)
        if self.download:
            from filemem.ingestion.speech.asr_cache import ensure_pack
            ensure_pack(self.root, self.check)
        merged = (Path(self.root) / "onnx/decoder_model_merged_uint8.onnx").is_file()
        required = (["tokenizer.json", "config.json", "preprocessor_config.json", "generation_config.json",
                     "onnx/decoder_model_merged_uint8.onnx"] if merged else
                    ["model/tokenizer.json", "model/config.json", "model/preprocessor_config.json",
                     "model/generation_config.json", "model_opt/dec_init_fp32.onnx", "model_opt/dec_past_fp32.onnx"])
        if any(not (Path(self.root) / name).is_file() for name in required):
            raise FileMemError("Builtin ASR pack is incomplete: requires tokenizer/configs and the pinned onnx-community merged decoder (or the legacy split pack). No download or API fallback.", "parser_audio_setup", 6)
        return self

    def _exchange(self, request=b""):
        deadline = time.monotonic() + 120
        output = bytearray()
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            if request:
                selector.register(self.process.stdin, selectors.EVENT_WRITE)
            while True:
                self.check()
                if time.monotonic() >= deadline:
                    raise FileMemError("Local ASR exceeded its 120-second operation deadline.", "parser_audio_timeout", 1)
                for key, _ in selector.select(0.1):
                    if key.fileobj is self.process.stdin:
                        sent = os.write(self.process.stdin.fileno(), request[:4096])
                        request = request[sent:]
                        if not request:
                            selector.unregister(self.process.stdin)
                    else:
                        block = os.read(self.process.stdout.fileno(), 65536)
                        if not block:
                            raise ValueError("worker_closed")
                        output.extend(block)
                        if len(output) > 256 * 1024:
                            raise ValueError("worker_output_limit")
                        if output.endswith(b"\n"):
                            result = json.loads(output)
                            if isinstance(result, dict) and result.get("error") == "token_limit":
                                limit = (self.provenance or {}).get("max_tokens")
                                ceiling = f"{limit} tokens" if type(limit) is int and limit > 0 else "its token limit"
                                raise FileMemError(f"Local ASR reached {ceiling} without completing the clip; no partial transcript was published.", "parser_audio_limit", 1)
                            if not isinstance(result, dict) or "error" in result:
                                raise ValueError("worker_failed")
                            self.check()
                            return result

    def transcribe(self, wav):
        self.check()
        if len(wav) > 960044:
            raise FileMemError("Local ASR clip/call limit exceeded.", "parser_audio_limit", 1)
        if self.calls >= 480:
            self.__exit__(None, None, None)
            self.process = self.working = None
            self.calls = 0
        try:
            self.start()
            self.calls += 1
            result = self._exchange(base64.b64encode(wav) + b"\n")
            text = result["text"]
            if not isinstance(text, str) or "\x00" in text or len(text.encode()) > 32768:
                raise ValueError("invalid_transcript")
            provenance = result.get("provenance")
            if isinstance(provenance, dict):
                self.provenance = provenance
            reply = {"text": text, "provenance": self.provenance}
            windows = result.get("split_windows")
            if type(windows) is int and 1 < windows <= 8:
                reply["split_windows"] = windows
            return reply
        except FileMemError:
            raise
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise FileMemError("Local ASR worker failed: check pack, audio dependencies, language and worker/token limits. No API fallback.", "parser_local_asr_worker", 1) from exc

    def start(self):
        """Load and prime the graph without transcribing any source audio."""
        self.check()
        if self.process is not None:
            if self.process.poll() is None:
                return
            self.__exit__(None, None, None)
            self.process = self.working = None
            self.calls = 0
        self.working = tempfile.TemporaryDirectory(prefix="filemem-local-asr-")
        worker_env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8",
                      "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": str(self.threads)}
        # Preserve only device/runtime discovery variables needed by CUDA.
        for name in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "LD_LIBRARY_PATH"):
            if os.environ.get(name):
                worker_env[name] = os.environ[name]
        self.process = subprocess.Popen(
            [sys.executable, "-I", "-B", str(Path(__file__).parents[1] / "sandbox" / "local_asr_worker.py"),
             self.root, self.language, str(self.threads), str(self.beam_size)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            cwd=self.working.name,
            env=worker_env,
        )
        os.set_blocking(self.process.stdin.fileno(), False)
        os.set_blocking(self.process.stdout.fileno(), False)
        self.provenance = self._exchange()["ready"]

    def __exit__(self, *exc):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait()
            self.process.stdin.close()
            self.process.stdout.close()
        if self.working is not None:
            self.working.cleanup()


class ASRPool:
    """Application-owned bounded graph workers; each lease owns its I/O exclusively."""
    def __init__(self):
        self.condition = threading.Condition()
        self.idle = []
        self.active = set()
        self.starting = 0
        self.closed = False
        self.warmup_thread = None
        self.warmup_status = {"state": "not_started"}
        self.chunk_cache = OrderedDict()
        self.cache_bytes = 0
        self.cache_hits = 0

    @staticmethod
    def key(settings):
        root = Path(model_path(settings)).resolve()
        # Replaced assets require a newly validated graph worker, even at the same path.
        paths = [root / name for name in (
            "tokenizer.json", "config.json", "preprocessor_config.json", "generation_config.json",
            "onnx/decoder_model_merged_uint8.onnx", "model/tokenizer.json", "model/config.json",
            "model/preprocessor_config.json", "model/generation_config.json",
            "model_opt/dec_init_fp32.onnx", "model_opt/dec_past_fp32.onnx",
        )]
        paths.append(Path(__file__).parents[1] / "assets" / "whisper_encoder_int8.onnx")
        identity = []
        for path in paths:
            if path.is_file():
                s = path.stat()
                identity.append((str(path), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns))
        return (str(root), settings["models.asr.language"], settings.get("models.asr.local_threads", 2),
                tuple(identity), settings.get("models.asr.local_beam_size", 1))

    @contextmanager
    def lease(self, settings, check):
        limit = int(settings.get("models.asr.local_workers", 2))
        key = self.key(settings)
        def current_check():
            if self.closed:
                raise FileMemError("Local ASR pool is closed.", "parser_audio_setup", 6)
            check()
        worker = None
        while worker is None:
            check()
            with self.condition:
                if self.closed:
                    raise FileMemError("Local ASR pool is closed.", "parser_audio_setup", 6)
                while self.idle and self.idle[-1][0] != key:
                    _, retired = self.idle.pop()
                    retired.__exit__(None, None, None)
                while self.idle and len(self.idle) + len(self.active) + self.starting > limit:
                    _, retired = self.idle.pop()
                    retired.__exit__(None, None, None)
                if len(self.active) + self.starting >= limit:
                    self.condition.wait(0.1)
                    continue
                if self.idle:
                    _, worker = self.idle.pop()
                    self.active.add(worker)
                    break
                if len(self.active) + self.starting < limit:
                    self.starting += 1
                    break
                self.condition.wait(0.1)
        if worker is None:
            try:
                worker = LocalASR(settings, current_check)
                worker.__enter__()
                # ensure_pack may have installed the default cache.
                key = self.key(settings)
            except BaseException:
                if worker is not None:
                    worker.__exit__(None, None, None)
                with self.condition:
                    self.starting -= 1
                    self.condition.notify_all()
                raise
            with self.condition:
                self.starting -= 1
                if self.closed:
                    worker.__exit__(None, None, None)
                    self.condition.notify_all()
                    raise FileMemError("Local ASR pool is closed.", "parser_audio_setup", 6)
                self.active.add(worker)
        worker.check = current_check
        healthy = True
        try:
            yield worker
        except BaseException as exc:
            healthy = isinstance(exc, FileMemError) and exc.code == "parser_audio_limit"
            raise
        finally:
            # Do not retain a completed run's callbacks/source lineage in the pool.
            worker.check = lambda: None
            with self.condition:
                self.active.discard(worker)
                process = getattr(worker, "process", None)
                if (healthy and not self.closed and getattr(worker, "calls", 0) < 480
                        and (process is None or process.poll() is None)):
                    self.idle.append((key, worker))
                else:
                    worker.__exit__(None, None, None)
                self.condition.notify_all()

    def warmup(self, settings, stage_recorder=None):
        if settings.get("models.asr.backend") != "builtin" or not settings.get("models.asr.warmup", True):
            return
        if not Path(model_path(settings)).is_dir():
            # Starting the service must not download a model nobody asked for.
            self.warmup_status = {"state": "not_installed"}
            return
        def run():
            self.warmup_status = {"state": "loading"}
            try:
                def check():
                    if self.closed:
                        raise FileMemError("ASR warmup cancelled.", "cancelled", 1)
                with (stage_recorder("asr_warmup") if stage_recorder else nullcontext()), ExitStack() as stack:
                    workers = [stack.enter_context(self.lease(settings, check))
                               for _ in range(int(settings.get("models.asr.local_workers", 2)))]
                    for worker in workers:
                        worker.start()
                self.warmup_status = {
                    "state": "ready", "workers": len(workers),
                    "devices": [worker.provenance.get("device", "unknown") for worker in workers],
                    "execution_providers": [worker.provenance.get("execution_provider", "unknown") for worker in workers],
                    "fallback_reasons": [worker.provenance.get("fallback_reason") for worker in workers],
                }
            except Exception as exc:
                self.warmup_status = {"state": "error", "code": getattr(exc, "code", "parser_audio_setup")}
                import logging
                logging.getLogger(__name__).warning("Builtin ASR warmup failed: %s", self.warmup_status["code"])
        if self.warmup_thread is None or not self.warmup_thread.is_alive():
            self.warmup_thread = threading.Thread(target=run, name="filemem-asr-warmup", daemon=True)
            self.warmup_thread.start()

    def client(self, settings, check):
        pool = self
        class Client:
            supports_usage = True
            concurrency = int(settings.get("models.asr.local_workers", 2))
            def check(self):
                check()
            def transcribe(self, wav, usage=None):
                usage = usage if usage is not None else {}
                check()
                key = (pool.key(settings), hashlib.sha256(wav).hexdigest())
                enabled = settings.get("models.asr.cache_chunks", True)
                if enabled:
                    with pool.condition:
                        saved = pool.chunk_cache.get(key)
                        if saved is not None:
                            pool.chunk_cache.move_to_end(key)
                            pool.cache_hits += 1
                    if saved is not None:
                        check()
                        usage.update(cache_hit=True, inference_performed=False)
                        return copy.deepcopy(saved[0])
                usage["cache_hit"] = False
                with pool.lease(settings, check) as worker:
                    result = worker.transcribe(wav)
                    provenance = worker.provenance
                usage["inference_performed"] = True
                if isinstance(provenance, dict):
                    with pool.condition:
                        if pool.warmup_status.get("state") == "ready":
                            pool.warmup_status = {
                                **pool.warmup_status,
                                "last_device": provenance.get("device"),
                                "last_execution_provider": provenance.get("execution_provider"),
                                "last_fallback_reason": provenance.get("fallback_reason"),
                            }
                check()
                if enabled:
                    saved = copy.deepcopy(result)
                    size = len(json.dumps(saved).encode())
                    with pool.condition:
                        if not pool.closed and size <= 32768:
                            old = pool.chunk_cache.pop(key, None)
                            if old is not None:
                                pool.cache_bytes -= old[1]
                            pool.chunk_cache[key] = (saved, size)
                            pool.cache_bytes += size
                            while len(pool.chunk_cache) > 512 or pool.cache_bytes > 8 * 1024**2:
                                _, (_, removed) = pool.chunk_cache.popitem(last=False)
                                pool.cache_bytes -= removed
                return result
        return Client()

    def clear_cache(self):
        with self.condition:
            self.chunk_cache.clear()
            self.cache_bytes = 0

    def close(self):
        with self.condition:
            self.closed = True
            self.chunk_cache.clear()
            self.cache_bytes = 0
            workers = [w for _, w in self.idle]
            self.idle.clear()
            # Active leases observe shutdown at their next control check; kill
            # the worker to interrupt any pending pipe operation as well.
            for worker in self.active:
                if getattr(worker, "process", None) is not None and worker.process.poll() is None:
                    worker.process.kill()
            self.condition.notify_all()
        for worker in workers:
            worker.__exit__(None, None, None)
        if self.warmup_thread is not None:
            self.warmup_thread.join(timeout=5)
