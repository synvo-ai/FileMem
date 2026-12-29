"""CPU ONNX Silero/Whisper. Assets are local and integrity checked before use.

Whisper frontend and merged decoder cache handling adapted from the inspected
FileMem local-ASR implementation; no imports from or paths into that project.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from portable_file_parser.tools.contracts import ToolError

# FileMem ships the pinned VAD graph with its audio worker. Reuse that packaged
# asset rather than looking for a nonexistent duplicate under tools/assets.
ASSETS = Path(__file__).resolve().parents[2] / "filemem" / "ingestion" / "assets"


def model_assets(model_dir=None):
    root = Path(model_dir).expanduser() if model_dir else ASSETS
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for name, record in manifest["files"].items():
        path = root / name
        if path.resolve().is_relative_to(root.resolve()) is False:
            raise ToolError("invalid model manifest path")
        if not path.is_file() or path.stat().st_size != record["size"]:
            raise ToolError(f"model asset missing or wrong size: {name}")
        digest = hashlib.sha256()
        with path.open("rb") as source:
            while block := source.read(1024 * 1024):
                digest.update(block)
        if digest.hexdigest() != record["sha256"]:
            raise ToolError(f"model integrity mismatch: {name}")
    return root, manifest


def session(path):
    import onnxruntime as ort
    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


class SileroVAD:
    def __init__(self, model_dir=None):
        import numpy as np
        root, manifest = model_assets(model_dir)
        self.session = session(root / "silero_vad.onnx")
        self.np = np
        self.provenance = {"backend": "onnx-cpu", "model": "silero-vad",
                           "framing": "continuous-512-samples:v2",
                           "sha256": manifest["files"]["silero_vad.onnx"]["sha256"]}

    def stream(self, options):
        """Create one recurrent VAD state for a continuous selected range."""
        return SileroVADStream(self, options)

    def detect(self, samples, options, check=lambda: None):
        stream = self.stream(options)
        regions = stream.push(samples, check)
        regions.extend(stream.finish())
        return regions


class SileroVADStream:
    """Continuous 512-sample frames, recurrent state and speech assembly.

    Decoder-window boundaries must not pad frames or contaminate the 64-sample
    model context. Only the selected-range tail may be padded, exactly once.
    """

    def __init__(self, owner, options):
        np = owner.np
        self.owner = owner
        self.options = options
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, 64), dtype=np.float32)
        self.offset = 0
        self.start = self.quiet = None
        self.regions = []
        self.pending = np.empty(0, dtype=np.float32)
        self.finished = False
        self._check = lambda: None

    def _finish_region(self, end):
        if (self.start is not None
                and (end - self.start) / 16000 >= self.options.vad_min_speech_seconds):
            self.regions.append({
                "start": self.start / 16000,
                "end": min(end, self.offset) / 16000,
            })
        self.start = self.quiet = None

    def _drain(self):
        regions, self.regions = self.regions, []
        return regions

    def push(self, samples, check=lambda: None):
        if self.finished:
            raise ToolError('VAD stream is already finished')
        np = self.owner.np
        self._check = check
        check()
        samples = np.asarray(samples, dtype=np.float32)
        cursor = 0
        if self.pending.size:
            needed = 512 - self.pending.size
            take = min(needed, len(samples))
            self.pending = np.concatenate((self.pending, samples[:take]))
            cursor = take
            if self.pending.size == 512:
                block, self.pending = self.pending, np.empty(0, dtype=np.float32)
                self._process(block, check)
            else:
                return self._drain()
        stop = cursor + (len(samples) - cursor) // 512 * 512
        for local_offset in range(cursor, stop, 512):
            self._process(samples[local_offset:local_offset + 512], check)
        # Keep at most 511 samples, never a view retaining the whole PCM window.
        self.pending = samples[stop:].copy()
        return self._drain()

    def _process(self, block, check):
        check()
        np = self.owner.np
        frame = np.zeros((1, 576), dtype=np.float32)
        frame[:, :64] = self.context
        frame[0, 64:64 + len(block)] = block
        probability, self.state = self.owner.session.run(None, {
            "input": frame, "state": self.state,
            "sr": np.asarray(16000, dtype=np.int64),
        })
        value = float(np.asarray(probability).reshape(-1)[0])
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ToolError("VAD returned invalid probability")
        self.context = frame[:, -64:].copy()
        offset = self.offset
        if value >= self.options.vad_threshold:
            if self.start is None:
                self.start = offset
            self.quiet = None
        elif value < max(0, self.options.vad_threshold - .15) and self.start is not None:
            if self.quiet is None:
                self.quiet = offset
            if ((offset - self.quiet) / 16000 >= self.options.vad_min_silence_seconds):
                self._finish_region(self.quiet)
        self.offset += len(block)

    def finish(self):
        if self.finished:
            return []
        self.finished = True
        if self.pending.size:
            block, self.pending = self.pending, self.owner.np.empty(0, dtype=self.owner.np.float32)
            self._process(block, self._check)
        self._finish_region(self.quiet if self.quiet is not None else self.offset)
        return self._drain()


def mel_features(samples, np):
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


class WhisperASR:
    def __init__(self, model_dir=None, language="auto"):
        import numpy as np
        root, manifest = model_assets(model_dir)
        self.np = np
        self.encoder = session(root / "whisper_encoder_int8.onnx")
        self.decoder = session(root / "whisper/onnx/decoder_model_merged_uint8.onnx")
        self.generation = json.loads((root / "whisper/generation_config.json").read_text())
        tokenizer = json.loads((root / "whisper/tokenizer.json").read_text())
        vocab = {**tokenizer["model"]["vocab"], **{t["content"]: t["id"] for t in tokenizer["added_tokens"]}}
        self.tokens = {v: k for k, v in vocab.items() if v < 50257}
        # GPT-2/Whisper byte alphabet: assign missing bytes consecutive Unicode codepoints.
        visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        missing = [v for v in range(256) if v not in visible]
        self.byte_map = {chr(c): v for c, v in zip(visible + list(range(256, 256 + len(missing))), visible + missing)}
        self.language = language
        if language != "auto" and f"<|{language}|>" not in self.generation["lang_to_id"]:
            raise ToolError("unsupported Whisper language")
        self.provenance = {"backend": "onnx-cpu", "model": "whisper-tiny", "language": language,
                           "decoding": "greedy_cached", "max_tokens": 128, "assets": manifest["files"]}

    def transcribe(self, samples, check=lambda: None):
        np = self.np
        if not 0 < len(samples) <= 480000:
            raise ToolError("Whisper clip must be <=30 seconds at 16 kHz")
        check()
        hidden = self.encoder.run(None, {"input_features": mel_features(samples, np)})[0]
        def step(tokens, past=None):
            check()
            cached = past is not None
            if past is None:
                past = {i.name: np.zeros((1, 6, 0, 64), np.float32) for i in self.decoder.get_inputs() if i.name.startswith("past_key_values.")}
            feed = {"input_ids": np.array([tokens], np.int64), "encoder_hidden_states": hidden,
                    "use_cache_branch": np.array([cached], dtype=np.bool_), **past}
            output = dict(zip([o.name for o in self.decoder.get_outputs()], self.decoder.run(None, feed)))
            past.update({k.replace("present.", "past_key_values."): v for k, v in output.items()
                         if k.startswith("present.") and (not cached or ".decoder." in k)})
            return output["logits"][0, -1].copy(), past
        languages = self.generation["lang_to_id"]
        if self.language == "auto":
            scores, _ = step([50258])
            ids = list(languages.values())
            language = ids[int(np.argmax(scores[ids]))]
        else:
            language = languages[f"<|{self.language}|>"]
        scores, past = step([50258, language, 50359, 50363])
        tokens = []
        for index in range(128):
            suppressed = list(self.generation.get("suppress_tokens") or [])
            if index == 0:
                suppressed += self.generation.get("begin_suppress_tokens") or []
            scores[suppressed] = -np.inf
            scores[50258:] = -np.inf
            if not np.isfinite(scores).any():
                raise ToolError("Whisper invalid logits")
            token = int(np.argmax(scores))
            if token == 50257:
                encoded = "".join(self.tokens[t] for t in tokens)
                return bytes(self.byte_map[c] for c in encoded).decode("utf-8", errors="replace").strip()
            tokens.append(token)
            scores, past = step([token], past)
        raise ToolError("Whisper token limit; incomplete transcript not published")
