"""Pinned Xenova tiny hybrid graphs; isolated CPU/CUDA inference, no downloads."""

import base64
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import resource
import subprocess
import shutil
import stat
import sys
import wave
import gc

GRAPHS = {
    "encoder_i8.onnx": "bf45e9478042af8c1cc8ef679b0d0a51749a389b24c03eb85b69ced7a89bf8a4",
    "dec_init_fp32.onnx": "8358e3a8a777eca41a9dd44a61b58774f33ff1510422afcd33ca39290ffec031",
    "dec_past_fp32.onnx": "b1b314652aa357b82972918602238a7e663778a0584ae2d3d470c1d8bf1358e0",
}
COMMUNITY_REVISION = "ff4177021cc41f7db950912b73ea4fdf7d01d8e7"
COMMUNITY_DECODER = "decoder_model_merged_uint8.onnx"
COMMUNITY_SHA256 = "8dca2dedbb3aaa64e840d60d9f58f12f5b6b259f62b6dcffe4b37a4d1edce808"
CUDA_MIN_FREE_MIB = 1536
# The pinned decoder has 448 positions; leave room for its four-token prefix.
MAX_OUTPUT_TOKENS = 384
# A clip that reaches the ceiling is halved (at a low-energy point) and each
# half transcribed, at most this many levels deep (<= 4 windows, 7 decodes).
MAX_SPLIT_DEPTH = 2
MIN_SPLIT_SAMPLES = 16000


def gpu_memory_preflight():
    """Read free memory on CUDA device 0 before loading the runtime."""
    binary = shutil.which("nvidia-smi", path="/usr/bin:/bin")
    if not binary:
        return None, "nvidia_smi_unavailable"
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    device_id = visible.split(",", 1)[0].strip() if visible else "0"
    if device_id in {"", "-1"}:
        return None, "cuda_device_hidden"
    try:
        result = subprocess.run(
            [binary, "--query-gpu=memory.free", "--format=csv,noheader,nounits", f"--id={device_id}"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=3, check=True, text=True,
            env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
        )
        free_mib = int(result.stdout.strip().splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None, "gpu_memory_probe_unavailable"
    if free_mib < CUDA_MIN_FREE_MIB:
        return None, f"insufficient_gpu_memory:{free_mib}MiB"
    return free_mib, None


def cuda_preflight(memory_probe):
    """Check CUDA provider after the bounded free-memory preflight."""
    if memory_probe[0] is None:
        return None, memory_probe[1]
    try:
        import onnxruntime as ort
    except Exception:
        return None, "onnxruntime_unavailable"
    ort.disable_telemetry_events()
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        return None, "cuda_execution_provider_unavailable"
    return "CUDAExecutionProvider", None


def read_asset(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError("asset_limit")
        value = source.read(limit + 1)
    if len(value) > limit:
        raise ValueError("asset_limit")
    return value


def mel_features(samples, np):
    """16 kHz Whisper Slaney log-mel, bounded to one 30-second window."""
    if not 0 < len(samples) <= 480000:
        raise ValueError("clip_limit")
    audio = np.zeros(480000, np.float32)
    audio[:len(samples)] = samples
    audio = np.pad(audio, (200, 200), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(audio, 400)[::160][:-1]
    power = abs(np.fft.rfft(frames * np.hanning(401)[:-1], axis=-1)) ** 2
    logstep = np.log(6.4) / 27
    mel = np.linspace(0, 15 + np.log(8) / logstep, 82)
    hz = mel * (200 / 3)
    high = mel >= 15
    hz[high] = 1000 * np.exp(logstep * (mel[high] - 15))
    freq = np.linspace(0, 8000, 201)[:, None]
    down = (freq - hz[:-2]) / (hz[1:-1] - hz[:-2])
    up = (hz[2:] - freq) / (hz[2:] - hz[1:-1])
    filters = np.maximum(0, np.minimum(down, up)) * (2 / (hz[2:] - hz[:-2]))
    logs = np.log10(np.maximum(power @ filters, 1e-10))
    return ((np.maximum(logs, logs.max() - 8) + 4) / 4).T[None].astype(np.float32)


def byte_decoder():
    values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars = values[:]
    extra = 0
    for value in range(256):
        if value not in values:
            values.append(value)
            chars.append(256 + extra)
            extra += 1
    return {chr(char): value for value, char in zip(values, chars)}


class Graphs:
    def __init__(self, root, merged=False, threads=1, provider="CPUExecutionProvider"):
        import numpy as np
        import onnxruntime as ort

        ort.disable_telemetry_events()
        if provider == "CUDAExecutionProvider" and callable(getattr(ort, "preload_dlls", None)):
            ort.preload_dlls(directory="")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        options.enable_cpu_mem_arena = False
        options.log_severity_level = 3
        self.sessions = []
        self.merged = merged
        self.provider = provider
        self.hashes = ({"encoder_i8.onnx": GRAPHS["encoder_i8.onnx"], COMMUNITY_DECODER: COMMUNITY_SHA256}
                       if merged else GRAPHS)
        for name, digest in self.hashes.items():
            path = (Path(__file__).parents[1] / "assets" / "whisper_encoder_int8.onnx"
                    if name == "encoder_i8.onnx" else Path(root) / ("onnx" if merged else "model_opt") / name)
            blob = read_asset(path, 256 * 1024**2)
            if hashlib.sha256(blob).hexdigest() != digest:
                raise ValueError("unsupported_graph_hash")
            providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                         if provider == "CUDAExecutionProvider" else ["CPUExecutionProvider"])
            session = ort.InferenceSession(blob, options, providers=providers)
            if provider not in session.get_providers():
                raise ValueError("execution_provider_unavailable")
            self.sessions.append(session)
        self.np, self.runtime_version = np, ort.__version__

    def encode(self, samples):
        return self.sessions[0].run(None, {"input_features": mel_features(samples, self.np)})[0]

    def step(self, tokens, hidden=None, past=None):
        np = self.np
        if self.merged:
            session = self.sessions[1]
            cached = past is not None
            if not cached:
                self.hidden = hidden
                past = {i.name: np.zeros((1, 6, 0, 64), np.float32)
                        for i in session.get_inputs() if i.name.startswith("past_key_values.")}
            feed = {"input_ids": np.array([tokens], np.int64), "encoder_hidden_states": self.hidden,
                    "use_cache_branch": np.array([cached], dtype=np.bool_), **past}
            outputs = dict(zip([o.name for o in session.get_outputs()], session.run(None, feed)))
            # The cached branch emits empty cross-attention placeholders. Keep
            # the prefill's encoder KV; replacing it causes reshape failures.
            past.update({k.replace("present.", "past_key_values."): v for k, v in outputs.items()
                         if k.startswith("present.") and (not cached or ".decoder." in k)})
            return outputs["logits"][0, -1].copy(), past
        session = self.sessions[1 if past is None else 2]
        feed = {"input_ids": np.array([tokens], np.int64)}
        if past is None:
            feed["encoder_hidden_states"] = hidden
            past = {}
        else:
            feed.update({i.name: past[i.name] for i in session.get_inputs() if i.name != "input_ids"})
        outputs = dict(zip([o.name for o in session.get_outputs()], session.run(None, feed)))
        past.update({k.replace("present.", "past_key_values."): v for k, v in outputs.items() if k.startswith("present.")})
        return outputs["logits"][0, -1].copy(), past


class Whisper:
    def __init__(self, root, language, threads=1, gpu_preflight=None, beam_size=1):
        if type(beam_size) is not int or not 1 <= beam_size <= 4:
            raise ValueError("beam_limit")
        self.beam_size = beam_size
        root = Path(root)
        merged = (root / "onnx" / COMMUNITY_DECODER).is_file()
        asset_root = root if merged else root / "model"
        assets = {name: read_asset(asset_root / name, 8 * 1024**2 if name == "tokenizer.json" else 65536)
                  for name in ("tokenizer.json", "config.json", "generation_config.json", "preprocessor_config.json")}
        config = json.loads(assets["config.json"])
        frontend = json.loads(assets["preprocessor_config.json"])
        if any(config.get(k) != v for k, v in {"model_type": "whisper", "d_model": 384, "vocab_size": 51865}.items()):
            raise ValueError("model_config")
        if any(frontend.get(k) != v for k, v in {"sampling_rate": 16000, "feature_size": 80, "n_fft": 400, "hop_length": 160, "chunk_length": 30}.items()):
            raise ValueError("frontend_config")
        self.generation = json.loads(assets["generation_config.json"])
        tokenizer = json.loads(assets["tokenizer.json"])
        if tokenizer["model"]["type"] != "BPE":
            raise ValueError("tokenizer_contract")
        vocab = tokenizer["model"]["vocab"]
        vocab = {**vocab, **{item["content"]: item["id"] for item in tokenizer["added_tokens"]}}
        for key, value in {"<|endoftext|>": 50257, "<|startoftranscript|>": 50258,
                           "<|transcribe|>": 50359, "<|notimestamps|>": 50363}.items():
            if vocab.get(key) != value:
                raise ValueError("special_token_contract")
        self.tokens = {v: k for k, v in vocab.items() if isinstance(v, int) and 0 <= v < 50257}
        if len(self.tokens) != 50257:
            raise ValueError("incomplete_vocabulary")
        self.bytes = byte_decoder()
        if any(c not in self.bytes for text in self.tokens.values() for c in text):
            raise ValueError("byte_vocabulary")
        self.language = language
        self.languages = self.generation["lang_to_id"]
        if language != "auto" and f"<|{language}|>" not in self.languages:
            raise ValueError("unsupported_language")
        selected_provider, fallback_reason = gpu_preflight or (None, "gpu_probe_not_run")
        selected_provider = selected_provider or "CPUExecutionProvider"
        try:
            self.graphs = Graphs(root, merged=merged, threads=threads,
                                 provider=selected_provider)
            self._prime_graphs()
        except Exception as exc:
            if selected_provider != "CUDAExecutionProvider":
                raise
            fallback_reason = "gpu_session_init_failed:" + type(exc).__name__
            self.graphs = None
            gc.collect()
            self.graphs = Graphs(root, merged=merged, threads=threads,
                                 provider="CPUExecutionProvider")
            self._prime_graphs()
        self.cpu_fallback = None
        if self.graphs.provider == "CUDAExecutionProvider":
            # Prepare CPU sessions before the final syscall filter so a device
            # failure during a later clip can fall back without reopening files
            # or creating runtime threads in the restricted worker.
            self.cpu_fallback = Graphs(root, merged=merged, threads=threads,
                                       provider="CPUExecutionProvider")
            self._prime_graphs(self.cpu_fallback)
        self.provenance = {"backend": "builtin", "model": "onnx-community/whisper-tiny" if merged else "Xenova/whisper-tiny",
                           "profile": "encoder_int8_decoder_merged_uint8" if merged else "encoder_int8_decoder_fp32",
                           "decoder_revision": COMMUNITY_REVISION if merged else None,
                           "encoder_origin": "Xenova/whisper-tiny optimized INT8 export",
                           "graphs": self.graphs.hashes, "assets": {n: hashlib.sha256(b).hexdigest() for n, b in assets.items()},
                           "runtime": self.graphs.runtime_version, "language": language, "threads": threads,
                           "execution_provider": self.graphs.provider,
                           "device": "gpu" if self.graphs.provider == "CUDAExecutionProvider" else "cpu",
                           "fallback_reason": fallback_reason,
                           "decoding": "greedy_cached_v3" if beam_size == 1 else "beam_cached_v2",
                           "token_ceiling_policy": "split_halves_max2_v1",
                           "beam_size": beam_size, "max_tokens": MAX_OUTPUT_TOKENS}
        self._prime_cuda_callbacks()

    def _prime_graphs(self, graphs=None):
        # Initialize CUDA and all graph kernels before the final syscall filter.
        graphs = graphs or self.graphs
        hidden = graphs.encode(graphs.np.zeros(512, graphs.np.float32))
        _, past = graphs.step([50258], hidden=hidden)
        graphs.step([50359], past=past)

    def _prime_cuda_callbacks(self):
        if self.graphs.provider != "CUDAExecutionProvider":
            return
        # CUDA's first full decoder pass initializes host callbacks used to
        # release copied buffers. Exercise that path with synthetic silence
        # before final seccomp blocks further thread creation.
        sample = io.BytesIO()
        with wave.open(sample, "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(bytes(16000 * 2))
        try:
            self.transcribe(sample.getvalue())
        except ValueError as exc:
            if str(exc) != "token_limit_no_partial_publication":
                raise

    def _fallback_to_cpu(self, error):
        if self.cpu_fallback is None:
            raise error
        previous = self.graphs
        self.graphs = self.cpu_fallback
        self.cpu_fallback = None
        self.provenance["execution_provider"] = "CPUExecutionProvider"
        self.provenance["device"] = "cpu"
        self.provenance["fallback_reason"] = "gpu_runtime_failed:" + type(error).__name__
        del previous
        gc.collect()

    def _encode(self, samples):
        try:
            return self.graphs.encode(samples)
        except Exception as exc:
            self._fallback_to_cpu(exc)
            return self.graphs.encode(samples)

    def _step(self, tokens, hidden=None, past=None):
        try:
            return self.graphs.step(tokens, hidden=hidden, past=past)
        except Exception as exc:
            self._fallback_to_cpu(exc)
            return self.graphs.step(tokens, hidden=hidden, past=past)

    def transcribe(self, wav):
        np = self.graphs.np
        with wave.open(io.BytesIO(wav), "rb") as audio:
            count = audio.getnframes()
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getcomptype()) != (1, 2, 16000, "NONE") or not 0 < count <= 480000:
                raise ValueError("invalid_pcm")
            raw = audio.readframes(count)
            if len(raw) != count * 2:
                raise ValueError("truncated_pcm")
        hidden = self._encode(np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768)
        if self.language == "auto":
            scores, _ = self._step([50258], hidden=hidden)
            ids = list(self.languages.values())
            language = ids[int(np.argmax(scores[ids]))]
        else:
            language = self.languages[f"<|{self.language}|>"]
        scores, past = self._step([50258, language, 50359, 50363], hidden=hidden)
        if getattr(self, "beam_size", 1) > 1:
            return self._beam_transcript(scores, past)
        tokens = []
        for step in range(MAX_OUTPUT_TOKENS):
            self._suppress(scores, step)
            token = int(np.argmax(scores))
            if token == 50257:
                encoded = "".join(self.tokens[t] for t in tokens)
                return bytes(self.bytes[c] for c in encoded).decode("utf-8", errors="replace").strip()
            tokens.append(token)
            scores, past = self._step([token], past=past)
        raise ValueError("token_limit_no_partial_publication")

    def _suppress(self, scores, step):
        np = self.graphs.np
        suppressed = list(self.generation.get("suppress_tokens") or [])
        if step == 0:
            suppressed += self.generation.get("begin_suppress_tokens") or []
        scores[suppressed] = -np.inf
        scores[50258:] = -np.inf
        if not np.isfinite(scores).any() or np.isnan(scores).any() or np.isposinf(scores).any():
            raise ValueError("invalid_logits")

    def _beam_transcript(self, scores, past):
        """Bounded search over the same pinned graph; only EOS paths may publish.

        Fork KV dictionaries, sharing immutable tensor values. Graphs.step
        replaces entries in its dictionary; sharing that dictionary across
        siblings would mix their decoder histories. Width never exceeds four,
        and each path retains the existing 384-step limit and parent watchdog.
        """
        np, width = self.graphs.np, self.beam_size
        active = [((), 0.0, scores, past)]
        finished = []
        for step in range(MAX_OUTPUT_TOKENS):
            candidates = []
            for tokens, total, logits, cache in active:
                self._suppress(logits, step)
                # Float64 keeps cumulative rankings stable for low-probability
                # alternatives; no sampling or text/language priors are added.
                logp = logits.astype(np.float64)
                logp -= logp.max()
                logp -= np.log(np.exp(logp).sum())
                ids = np.flatnonzero(np.isfinite(logp))
                ids = ids[np.argsort(-logp[ids], kind="stable")[:width + 1]]
                for token in ids:
                    sequence = (*tokens, int(token))
                    candidates.append((sequence, total + float(logp[token]), cache))
            candidates.sort(key=lambda row: (-row[1], row[0]))
            next_active = []
            for tokens, total, cache in candidates:
                if tokens[-1] == 50257:
                    finished.append((tokens, total))
                elif len(next_active) < width:
                    next_active.append((tokens, total, cache))
                if len(next_active) == width:
                    break
            # EOS is counted in the mean log-probability, never in the text.
            finished.sort(key=lambda row: (-row[1] / len(row[0]), row[0]))
            finished = finished[:width]
            if len(finished) >= width or not next_active or step + 1 == MAX_OUTPUT_TOKENS:
                break
            active = []
            for tokens, total, cache in next_active:
                logits, child_cache = self._step([tokens[-1]], past=dict(cache))
                active.append((tokens, total, logits, child_cache))
        if not finished:
            raise ValueError("token_limit_no_partial_publication")
        encoded = "".join(self.tokens[t] for t in finished[0][0][:-1])
        return bytes(self.bytes[c] for c in encoded).decode("utf-8", errors="replace").strip()


def split_wav(wav):
    """Split mono 16 kHz PCM at the quietest 20 ms frame near its middle."""
    try:
        with wave.open(io.BytesIO(wav), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getcomptype()) != (1, 2, 16000, "NONE"):
                return None
            count = audio.getnframes()
            raw = audio.readframes(count)
    except (wave.Error, EOFError):
        return None
    if count < 2 * MIN_SPLIT_SAMPLES or len(raw) != count * 2:
        return None
    frame = 320
    lo, hi = int(count * .4) // frame, int(count * .6) // frame
    best, best_energy = count // 2 // frame, None
    for index in range(lo, max(lo + 1, hi)):
        chunk = raw[index * frame * 2:(index + 1) * frame * 2]
        energy = sum(abs(int.from_bytes(chunk[i:i + 2], "little", signed=True))
                     for i in range(0, len(chunk), 2))
        if best_energy is None or energy < best_energy:
            best, best_energy = index, energy
    cut = best * frame
    pieces = []
    for part in (raw[:cut * 2], raw[cut * 2:]):
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(part)
        pieces.append(buffer.getvalue())
    return pieces


def transcribe_bounded(model, wav, depth=0):
    """Transcribe; on the token ceiling, split into bounded sub-windows.

    Returns (text, window_count). If any sub-window still reaches the ceiling at
    the depth limit the whole clip fails; partial text is never published.
    """
    try:
        return model.transcribe(wav), 1
    except ValueError as exc:
        if str(exc) != "token_limit_no_partial_publication" or depth >= MAX_SPLIT_DEPTH:
            raise
        halves = split_wav(wav)
        if halves is None:
            raise
    texts, windows = [], 0
    for half in halves:
        text, count = transcribe_bounded(model, half, depth + 1)
        windows += count
        if text.strip():
            texts.append(text.strip())
    return " ".join(texts), windows


def serve_requests(model, source, sink, *, max_clips=512):
    """Serve independent ASR clips; a token-ceiling clip does not poison later work."""
    for _ in range(max_clips):
        line = source.readline(1300000)
        if not line:
            return
        if not line.endswith(b"\n"):
            raise ValueError("request_limit")
        wav = base64.b64decode(line.strip(), validate=True)
        if len(wav) > 960044:
            raise ValueError("clip_limit")
        try:
            text, windows = transcribe_bounded(model, wav)
        except ValueError as exc:
            if str(exc) != "token_limit_no_partial_publication":
                raise
            print(json.dumps({"error": "token_limit"}), file=sink, flush=True)
            wav = line = None
            continue
        if len(text.encode()) > 32768:
            raise ValueError("text_limit")
        reply = {"text": text, "provenance": model.provenance}
        if windows > 1:
            reply["split_windows"] = windows
        print(json.dumps(reply), file=sink, flush=True)
        wav = text = line = None  # no last source clip held while a pooled worker waits


def main():
    resource.setrlimit(resource.RLIMIT_CPU, (3600, 3601))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024**2,) * 2)
    spec = importlib.util.spec_from_file_location("isolation", Path(__file__).with_name("worker.py"))
    isolation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(isolation)
    memory_probe = gpu_memory_preflight()
    gpu_preflight = cuda_preflight(memory_probe)
    address_limit = 64 * 1024**3 if gpu_preflight[0] else 3 * 1024**3
    resource.setrlimit(resource.RLIMIT_AS, (address_limit,) * 2)
    # CUDA's local driver uses AF_UNIX IPC during context creation; allow that
    # family only for a CUDA candidate, while denying Internet/raw sockets.
    isolation.restrict(network_only=True, allow_unix_sockets=bool(gpu_preflight[0]))
    threads = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    if not 1 <= threads <= 8:
        raise ValueError("thread_limit")
    beam_size = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    model = Whisper(sys.argv[1], sys.argv[2], threads=threads,
                    gpu_preflight=gpu_preflight, beam_size=beam_size)
    isolation.restrict()
    print(json.dumps({"ready": model.provenance}), flush=True)
    serve_requests(model, sys.stdin.buffer, sys.stdout)


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        print('{"error":"local_asr_worker_failure"}', flush=True)
        sys.exit(1)
    except Exception:
        print('{"error":"local_asr_worker_failure"}', flush=True)
        sys.exit(1)
