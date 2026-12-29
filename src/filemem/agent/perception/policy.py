"""Which tools raise fidelity, and which perception failures stay recoverable."""

# Every operation that can acquire a higher-fidelity representation must mark
# the run as having attempted escalation.  Keep the legacy names for retained
# workspaces, but include the canonical facade names so post-tool admissibility
# does not ask the model to escalate a second time.
ESCALATING_TOOLS = frozenset({
    "inspect_image", "escalate", "plan_escalation",
    "parse_document", "transcribe_audio",
    "caption_video_sparse", "caption_video_dense", "caption_video_query",
    "screen_video_candidates",
})
OBSERVATION_REQUEST_CONTRACTS = {
    ("builtin.mineru.portable", "document"): "portable-mineru-document-request:v1",
    ("builtin.office_r2.mineru", "document"): "office-mineru-document-request:v1",
    ("builtin.asr.portable", "audio"): "portable-asr-audio-request:v1",
    ("builtin.asr.portable.video", "audio"): "portable-video-audio-asr-request:v1",
}
# Media-inspection failures that degrade to a bounded observation instead of
# terminating the run. Permission/approval, revocation, stale
# evidence and cancellation are deliberately excluded and still terminate.
MEDIA_INSPECTION_FAILURES = frozenset(
    {
        "parser_vision_disabled",
        "parser_vision_setup",
        "parser_vision_provider",
        "parser_vision_limit",
        "parser_vision_timeout",
        "parser_video_decoder",
        "parser_video_timeout",
        "parser_video_limit",
        "parser_video_caption_format",
    }
)
