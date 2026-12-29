"""One bounded disk-backed PCM decode per selected range; no corpus-wide cache."""
import math
import wave

from portable_file_parser.tools.contracts import ToolError
from portable_file_parser.tools.media import run_ffmpeg


class DecodedAudio:
    def __init__(self, path, ranges, work, timeout, check):
        self.parts = []
        self.path, self.ranges, self.work = path, ranges, work
        self.timeout, self.check = timeout, check

    def prepare(self):
        total_bytes = 0
        # Hard bound: two hours of audio per request.
        if sum(end - start for start, end in self.ranges) > 7200:
            raise ToolError("decoded audio staging exceeds 7200 seconds")
        for i, (start, end) in enumerate(self.ranges):
            self.check()
            output = self.work / f"audio-range-{i}.wav"
            run_ffmpeg([
                "-ss", str(start), "-i", str(self.path), "-t", str(end - start),
                "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000",
                "-c:a", "pcm_s16le", str(output),
            ], self.timeout(), self.work)
            limit = math.ceil((end - start) * 16000) * 2 + 65536
            if output.stat().st_size > limit:
                raise ToolError("decoded audio exceeded planned byte budget")
            total_bytes += output.stat().st_size
            if total_bytes > 232 * 1024**2:
                raise ToolError("decoded audio staging byte budget exceeded")
            with wave.open(str(output), "rb") as audio:
                if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
                    raise ToolError("decoded PCM has an invalid format")
                if not audio.getnframes():
                    raise ToolError("selected audio range is empty")
            self.parts.append((start, end, output))
        return self

    def clip(self, _path, start, end, _work, _timeout):
        import numpy as np
        import io
        self.check()
        if not 0 < end - start <= 30.000001:
            raise ToolError("PCM read must be at most 30 seconds")
        buffers = []
        cursor = start
        for origin, stop, path in self.parts:
            a, b = max(start, origin), min(end, stop)
            if a >= b:
                continue
            if a > cursor + 1 / 16000:
                raise ToolError("ASR chunk crosses an unselected audio gap")
            with wave.open(str(path), "rb") as audio:
                offset = round((a - origin) * 16000)
                count = round((b - origin) * 16000) - offset
                audio.setpos(min(offset, audio.getnframes()))
                buffers.append(audio.readframes(count))
            cursor = b
        if cursor < end - 1 / 16000 or not buffers:
            raise ToolError("ASR chunk is outside decoded coverage")
        pcm = b"".join(buffers)
        if not pcm:
            raise ToolError("selected PCM clip is empty")
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        output = io.BytesIO()
        with wave.open(output, "wb") as audio:
            audio.setnchannels(1); audio.setsampwidth(2); audio.setframerate(16000)
            audio.writeframes(pcm)
        return samples, output.getvalue()
