"""Isolated PCM WAV/Silero worker; trusted checkpoint, no provider credentials."""

import hashlib
import importlib.util
import json
import math
import os
import resource
import stat
import sys
import wave

CHECKPOINT_SHA256 = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
RATE = 16000
WINDOW = 512
MAX_SECONDS = 3600
MAX_SEGMENTS = 2048
MAX_INPUT_BYTES = 128 * 1024 * 1024
INPUT_RATES = (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000)
SILENT_MP3_FRAME = b"\xff\xfb\x90\x00" + b"\x00" * 413
VAD_COALESCE_SAMPLES = RATE // 2


def normalized_frames(audio, np):
    """Bounded windowed-sinc conversion; global integer phase avoids block drift.

    Centered filtering compensates delay. Edge samples extend the endpoints;
    no samples are appended for filter latency. Seekable snapshots permit small
    overlapping reads, never a whole waveform or duration-sized phase array.
    """
    source_rate, frames, channels = audio.getframerate(), audio.getnframes(), audio.getnchannels()
    if source_rate == RATE:
        while audio.tell() < frames:
            count = min(WINDOW, frames - audio.tell())
            raw = audio.readframes(count)
            if len(raw) != count * channels * 2:
                raise ValueError("truncated_wav")
            yield np.frombuffer(raw, dtype="<i2").reshape(-1, channels).astype(np.int32).sum(axis=1) // channels
        return
    divisor = math.gcd(source_rate, RATE)
    phases = RATE // divisor
    radius = math.ceil(16 * max(1, source_rate / RATE))
    offsets = np.arange(-radius + 1, radius + 1)
    distance = offsets[None, :] - np.arange(phases)[:, None] / phases
    cutoff = 0.94 * min(1, RATE / source_rate)
    kernels = cutoff * np.sinc(cutoff * distance) * np.where(
        np.abs(distance) < radius, 0.5 + 0.5 * np.cos(np.pi * distance / radius), 0.0,
    )
    kernels /= kernels.sum(axis=1, keepdims=True)
    output_frames = (frames * RATE + source_rate - 1) // source_rate
    for offset in range(0, output_frames, WINDOW):
        positions = np.arange(offset, min(offset + WINDOW, output_frames), dtype=np.int64) * source_rate
        centers, remainders = positions // RATE, positions % RATE
        indices = np.clip(centers[:, None] + offsets, 0, frames - 1)
        first, last = int(indices.min()), int(indices.max()) + 1
        audio.setpos(first)
        raw = audio.readframes(last - first)
        if len(raw) != (last - first) * channels * 2:
            raise ValueError("truncated_wav")
        mono = np.frombuffer(raw, dtype="<i2").reshape(-1, channels).astype(np.float64).mean(axis=1)
        values = (mono[indices - first] * kernels[remainders // divisor]).sum(axis=1)
        yield np.clip(np.rint(values), -32768, 32767).astype(np.int16)


class SpeechRegions:
    """Bounded hysteresis state; timestamps are sample offsets, never rounded seconds."""

    def __init__(self):
        self.start = self.quiet = None
        self.regions = []

    def push(self, probability, offset):
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("invalid_probability")
        if probability >= 0.5:
            if self.start is None:
                self.start = offset
            self.quiet = None
        elif probability < 0.35 and self.start is not None:
            if self.quiet is None:
                self.quiet = offset
            if offset - self.quiet >= 1600:
                self._end(self.quiet)

    def _end(self, end):
        if self.start is not None and end - self.start >= 4000:
            start, end = max(0, self.start - 480), end + 480
            if self.regions and start - self.regions[-1][1] <= VAD_COALESCE_SAMPLES:
                self.regions[-1][1] = end
            else:
                self.regions.append([start, end])
                if len(self.regions) > MAX_SEGMENTS:
                    raise ValueError("speech_segment_limit")
        self.start = self.quiet = None

    def finish(self, samples):
        self._end(self.quiet if self.quiet is not None else samples)
        return [[start, min(end, samples)] for start, end in self.regions]


class Silero:
    def __init__(self, checkpoint):
        import numpy as np
        import onnxruntime as ort

        ort.disable_telemetry_events()

        # Pin the reviewed graph; no arbitrary external-data ONNX files or downloads.
        descriptor = os.open(checkpoint, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(descriptor, "rb") as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > 4 * 1024 * 1024:
                raise ValueError("invalid_checkpoint_file")
            model = source.read(4 * 1024 * 1024 + 1)
        if len(model) > 4 * 1024 * 1024 or hashlib.sha256(model).hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("unrecognized_checkpoint")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_cpu_mem_arena = False
        options.log_severity_level = 3
        self.session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
        if self.session.get_providers() != ["CPUExecutionProvider"]:
            raise ValueError("unexpected_provider")
        inputs = {item.name: item.type for item in self.session.get_inputs()}
        if inputs != {"input": "tensor(float)", "state": "tensor(float)", "sr": "tensor(int64)"}:
            raise ValueError("unexpected_graph_inputs")
        self.np = np
        self.reset()

    def reset(self):
        self.state = self.np.zeros((2, 1, 128), dtype=self.np.float32)
        self.context = self.np.zeros((1, 64), dtype=self.np.float32)

    def probability(self, samples):
        np = self.np
        frame = np.zeros((1, WINDOW + 64), dtype=np.float32)
        frame[:, :64] = self.context
        frame[0, 64:64 + len(samples)] = samples
        probability, state = self.session.run(None, {
            "input": frame, "state": self.state, "sr": np.asarray(RATE, dtype=np.int64),
        })
        if state.shape != (2, 1, 128) or not np.isfinite(state).all():
            raise ValueError("invalid_recurrent_state")
        self.state = state
        self.context = frame[:, -64:].copy()
        return float(np.asarray(probability).reshape(-1)[0])


def _vad(audio, pcm, detector, np, regions):
    offset = 0
    for mono in normalized_frames(audio, np):
        pcm.write(mono.astype("<i2").tobytes())
        probability = detector.probability(mono.astype(np.float32) / 32768.0)
        regions.push(probability, offset)
        offset += len(mono)
    return offset


class _MiniaudioSource:
    """Adapt the already-opened, seekable snapshot to miniaudio callbacks."""

    def __init__(self, source, decoder):
        self.source = source
        self.error_in_readcallback = None
        self._origins = {
            decoder.SeekOrigin.START: os.SEEK_SET,
            decoder.SeekOrigin.CURRENT: os.SEEK_CUR,
            decoder.SeekOrigin.END: os.SEEK_END,
        }

    def read(self, size):
        try:
            return self.source.read(size)
        except Exception as exc:
            self.error_in_readcallback = exc
            return b""

    def seek(self, offset, origin):
        try:
            self.source.seek(offset, self._origins[origin])
            return True
        except Exception as exc:
            self.error_in_readcallback = exc
            return False

    def close(self):
        # FileMem owns the snapshot descriptor; miniaudio owns only this adapter.
        return None


def _mp3_info(source, decoder):
    """Read a bounded prefix for MP3 format validation, then rewind."""
    source.seek(0)
    prefix = source.read(min(MAX_INPUT_BYTES, 1024 * 1024))
    source.seek(0)
    info = decoder.mp3_get_info(prefix)
    if info.sample_rate not in INPUT_RATES or info.nchannels not in (1, 2):
        raise ValueError("unsupported_mp3_parameters")
    return info


def _vad_mp3(source, pcm, detector, np, regions, decoder):
    """Decode MP3 incrementally to 16 kHz mono while preserving VAD state."""
    info = _mp3_info(source, decoder)
    adapter = _MiniaudioSource(source, decoder)
    stream = decoder.stream_any(
        adapter,
        source_format=decoder.FileFormat.MP3,
        output_format=decoder.SampleFormat.SIGNED16,
        nchannels=1,
        sample_rate=RATE,
        frames_to_read=WINDOW * 16,
    )
    offset = 0
    try:
        for decoded in stream:
            samples = np.frombuffer(decoded, dtype="<i2")
            for start in range(0, len(samples), WINDOW):
                mono = samples[start:start + WINDOW]
                if not len(mono):
                    continue
                if offset + len(mono) > RATE * MAX_SECONDS:
                    raise ValueError("audio_duration_limit")
                pcm.write(mono.astype("<i2", copy=False).tobytes())
                regions.push(detector.probability(mono.astype(np.float32) / 32768.0), offset)
                offset += len(mono)
    finally:
        stream.close()
    if adapter.error_in_readcallback is not None:
        raise ValueError("mp3_stream_read_failed") from adapter.error_in_readcallback
    if offset <= 0:
        raise ValueError("empty_mp3")
    source_samples = (offset * info.sample_rate + RATE - 1) // RATE
    return offset, info.sample_rate, source_samples


def process(source, pcm, detector, kind="wav", decoder=None):
    """Decode supported PCM16 WAV or MP3 into bounded 16 kHz VAD frames."""
    np = detector.np
    regions = SpeechRegions()
    detector.reset()
    if kind == "mp3":
        if decoder is None:
            raise ValueError("decoder_unavailable")
        offset, source_rate, frames = _vad_mp3(
            source, pcm, detector, np, regions, decoder,
        )
        resampler = "miniaudio_stream_v1"
    else:
        with wave.open(source, "rb") as audio:
            channels = audio.getnchannels()
            frames = audio.getnframes()
            source_rate = audio.getframerate()
            if (source_rate not in INPUT_RATES or channels not in (1, 2)
                    or audio.getsampwidth() != 2 or audio.getcomptype() != "NONE"
                    or not 0 < frames <= source_rate * MAX_SECONDS):
                raise ValueError("unsupported_wav_parameters")
            offset = _vad(audio, pcm, detector, np, regions)
        resampler = "windowed_sinc_v1" if source_rate != RATE else "identity"
    pcm.flush()
    return {"sample_rate": RATE, "samples": offset, "regions": regions.finish(offset),
            "source_sample_rate": source_rate, "source_samples": frames,
            "source_format": kind,
            "resampler": resampler,
            "checkpoint_sha256": CHECKPOINT_SHA256}


def sniff(source):
    """Identify a seekable RIFF/WAVE or ID3/MPEG audio container, then rewind."""
    head = source.read(12)
    source.seek(0)
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "wav"
    if head[:3] == b"ID3" or (len(head) >= 2 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0):
        return "mp3"
    raise ValueError("unrecognized_audio_container")


def main():
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3,) * 2)
    resource.setrlimit(resource.RLIMIT_CPU, (600, 601))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (RATE * MAX_SECONDS * 2,) * 2)
    spec = importlib.util.spec_from_file_location(
        "filemem_parser_isolation", os.path.join(os.path.dirname(__file__), "worker.py")
    )
    isolation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(isolation)
    isolation.die_with_parent()
    isolation.restrict(network_only=True)
    detector = Silero(sys.argv[1])
    # Warm up trusted runtime allocations/imports before denying opens/threads.
    detector.probability(detector.np.zeros(WINDOW, dtype=detector.np.float32))
    source = sys.stdin.buffer
    kind = sniff(source)
    decoder = None
    if kind == "mp3":
        import miniaudio

        decoder = miniaudio
        # Warm the bundled decoder before the default-deny filter is installed.
        decoder.mp3_read_s16(SILENT_MP3_FRAME)
    with os.fdopen(int(sys.argv[2]), "wb", closefd=False) as pcm:
        isolation.restrict()
        result = process(source, pcm, detector, kind, decoder)
        print(json.dumps(result))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print('{"error":"audio_dependency_checkpoint_or_parser_failure"}')
        sys.exit(1)
