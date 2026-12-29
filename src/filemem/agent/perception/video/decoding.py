"""Frames and media facts decoded from video files, cached for the run."""

from pathlib import Path

from filemem.agent.service import RunService


class VideoDecoding(RunService):
    """Frames and media facts decoded from video files, cached for the run."""

    def decode_frame(self, path, work, options, timeout, timestamp=None, frame=None):
        from portable_file_parser.tools.media import video_image

        key = ("frame-v3", str(path), timestamp, frame, options.max_image_resolution,
               options.limits.max_image_pixels, options.limits.max_request_bytes)
        return self._cached(
            key, path, lambda: video_image(path, work, options, timeout, timestamp, frame))

    def probe(self, path, timeout):
        from portable_file_parser.external import ffprobe

        return self._cached(("probe-v1", str(path)), path, lambda: ffprobe(path, timeout))

    def _cached(self, key, path, produce):
        return self.run.media_decode_cache.obtain(
            key, lambda: self.run.app._content_hash(Path(path)),
            lambda: self.run.check(rehash=True), produce)
