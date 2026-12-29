"""Sampling bounds for sparse maps and focused video passes."""

import os

SPARSE_VIDEO_SEGMENT_SECONDS = 60.0
# Frames per 30 s of sparse sampling. 8 is the contract; a lower value (1-8) is
# a cost reduction selected by the operator's environment, never
# by a model or a document. It is part of the policy label reported in coverage.
SPARSE_VIDEO_FRAMES_PER_30S = int(os.environ.get("FILEMEM_SPARSE_VIDEO_FRAMES_PER_30S", "8"))
if not 1 <= SPARSE_VIDEO_FRAMES_PER_30S <= 8:
    raise RuntimeError("FILEMEM_SPARSE_VIDEO_FRAMES_PER_30S must be an integer from 1 to 8")
SPARSE_VIDEO_FPS = SPARSE_VIDEO_FRAMES_PER_30S / 30.0
SPARSE_VIDEO_MAX_FRAMES = 128
# 32 one-minute windows: the 128-frame sparse map spans 32 minutes of a long
# timeline (4 frames/window) instead of 10 windows (~25% of a 40-minute video).
SPARSE_VIDEO_MAX_SECONDS = 1920.0
# Query-conditioned R4 passes per video, each on its own located segment.
# Raised from 3: each pass is capped at VIDEO_REFINEMENT_MAX_FRAMES (12) frames
# on one <=60 s segment, so a clip costs at most 5*12=60 frames, and every pass
# is still bounded by harness.media_max_seconds, the run deadline and the
# provider-call estimate. Repeats of an identical window+question are served
# from the run cache and do not consume a pass.
VIDEO_QUERY_PASSES_PER_VIDEO = 5
# Wide-span query passes keep the previous 8-frame cap; narrow windows may use
# the backend limit so brief events are sampled densely.
VIDEO_QUERY_NARROW_SPAN_SECONDS = 30.0
VIDEO_QUERY_WIDE_MAX_FRAMES = 8
VIDEO_REFINEMENT_MAX_FRAMES = 12
SPARSE_VIDEO_MAX_IMAGE_PIXELS = 262_144
SPARSE_VIDEO_MAX_IMAGE_EDGE = 1024
VIDEO_REFINEMENT_MAX_IMAGE_PIXELS = 589_824
