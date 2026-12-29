"""Safe extraction guidance from allowlisted codes, never exception bodies."""

GUIDANCE = {
    "parser_audio_setup": ("setup", "Check the audio extra, builtin model pack or ASR model/credential configuration; then explicitly reindex."),
    "parser_audio_disabled": ("configuration", "Audio processing is off. Choose VAD, builtin ASR or API ASR before explicitly reindexing."),
    "parser_asr_approval_required": ("permission", "The owner must review separate ASR source disclosure approval before reindexing. Do not grant or upload automatically."),
    "parser_model_integrity": ("model_cache", "Pinned model size/checksum verification failed. Check the installed FileMem version and cache integrity; do not disable validation."),
    "parser_model_network": ("model_download", "Public model download failed. Check Hugging Face connectivity or supply a complete offline pack, then explicitly reindex."),
    "parser_model_timeout": ("model_download", "Model cache installation exceeded its deadline. Check connectivity or concurrent installation; explicitly reindex to retry."),
    "parser_model_cache": ("model_cache", "Model cache could not be prepared. Check free disk space, permissions and symlink-free cache paths."),
    "parser_asr_provider": ("asr", "ASR provider request failed. Check endpoint/model/credentials before reindexing; a retry may incur duplicate charges."),
    "parser_local_asr_worker": ("asr", "Builtin ASR worker failed. Check audio dependencies, isolation and model-pack compatibility before reindexing."),
    "parser_audio_limit": ("asr", "An audio or decoding limit was reached; inspect input length and language settings. No partial transcript was published."),
    "parser_vision_disabled": ("configuration", "Vision processing is off. Configure models.vision.backend before explicitly reindexing images."),
    "parser_vision_setup": ("setup", "Vision backend is incomplete or missing its optional extra; check the endpoint, model and installed extras before reindexing."),
    "parser_vision_approval_required": ("permission", "The owner must approve separate image disclosure for this non-local vision endpoint (filemem privacy approve-vision) before reindexing."),
    "parser_vision_limit": ("vision", "An image size, pixel or per-run vision-call limit was reached; inspect the input. No partial description was published."),
    "parser_vision_provider": ("vision", "Vision provider request failed or returned invalid output. Check endpoint/model/credentials before reindexing; a retry may incur duplicate charges."),
    "parser_vision_timeout": ("vision", "Vision extraction exceeded its deadline. Check the endpoint; no automatic retry was attempted."),
    "parser_video_decoder": ("video", "The external video decoder failed for this file. Check the ffmpeg install and codec support before explicitly reindexing."),
    "parser_video_timeout": ("video", "Video decoding exceeded its deadline. Inspect input length and decoder performance; no automatic retry was attempted."),
    "parser_video_limit": ("video", "A video decoding size, output or duration limit was reached; inspect the input. No partial subtitle or audio text was published."),
    "parser_timeout": ("extraction", "The isolated document parser exceeded its deadline. Inspect the file size or complexity and explicitly reindex; no automatic retry was attempted."),
    "parser_error": ("extraction", "A parser failed unexpectedly for this file. Inspect the file, extractor configuration and job log before explicitly reindexing."),
    "parser_portable": ("extraction", "The sandboxed portable parser failed. Check the portable extra, bwrap runtime and snapshot limits before explicitly reindexing."),
    "parser_portable_runtime": ("extraction", "The portable parser runtime or package is unavailable inside its sandbox; check the installed portable extra and interpreter path."),
    "parser_portable_sandbox": ("extraction", "The portable parser filesystem sandbox could not start; check bwrap, namespaces and process permissions."),
    "parser_portable_output": ("extraction", "The portable parser returned invalid output; check parser dependencies and snapshot format."),
    "parser_portable_unexpected": ("extraction", "The portable parser raised an unexpected internal error; inspect the isolated ingestion log before reindexing."),
    "unsupported_format": ("format", "This file type has no enabled extractor. Do not infer that its contents are empty."),
    "metadata_only": ("format", "Only operating-system metadata is indexed for this format; its contents were not read and are not evidence of its body."),
}


def diagnostic(reason, *, exception_type=None):
    stage, action = GUIDANCE.get(reason, (
        "extraction", "Inspect the source and ingestion job; resolve the reported issue before explicitly reindexing. No automatic retry or upload."))
    result = {"code": reason, "stage": stage, "next_action": action,
              "automatic_retry": False}
    if exception_type:
        result["exception_type"] = str(exception_type)[:80]
    return result
