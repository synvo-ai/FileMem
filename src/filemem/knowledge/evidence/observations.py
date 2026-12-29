"""Pure representation/support assessment; no storage, model calls or authority."""

import unicodedata

from filemem.knowledge.calibration.certification import CLAIM_TYPES
from filemem.errors import FileMemError

POLICY_VERSION = "observation-v2"

# Fidelity is a property of the representation contract, not a consequence of
# the producer's package/name prefix. Keep this closed so newly added producers
# cannot silently acquire R1 certification metadata.
_RESOLUTION_BY_EXTRACTOR = {
    "builtin.metadata": "R0",
    "builtin.fsmeta": "R0",
    "builtin.image": "R0",
    "builtin.video": "R0",
    "builtin.audio_container": "R0",
    "builtin.checkpoint": "R0",
    "builtin.pt": "R0",
    "builtin.pth": "R0",
    "builtin.mp4": "R0",
    "builtin.m4v": "R0",
    "builtin.mov": "R0",
    "builtin.webm": "R0",
    "builtin.mkv": "R0",
    "builtin.utf8": "R1",
    "builtin.pdf": "R1",
    "builtin.docx": "R1",
    "builtin.pptx": "R1",
    "builtin.xlsx": "R1",
    "builtin.eml": "R1",
    "builtin.ics": "R1",
    "builtin.ipynb": "R1",
    "builtin.silero_asr": "R2",
    "builtin.asr": "R2",
    "builtin.asr.portable": "R2",
    "builtin.asr.portable.video": "R2",
    "builtin.whisper-tiny": "R2",
    "builtin.vad": "R2",
    "builtin.vad.portable.video": "R2",
    "builtin.mineru.portable": "R2",
    "builtin.office_r2.mineru": "R2",
    "builtin.office.visual": "R2",
    "builtin.pdf.visual": "R2",
    "builtin.vision": "R2",
    "builtin.vision.portable_video": "R2",
    "builtin.vision.portable_video.screen": "R2",
    "builtin.vision.portable_video.dense": "R3",
    "builtin.vision.inspect": "R4",
    "builtin.vision.video.query": "R4",
    "builtin.vision.video.revisit": "R4",
    "builtin.vision.video.sampled": "R3",
    "builtin.vision.portable_video.query": "R4",
    "builtin.pdf.visual.query": "R4",
    "builtin.pdf.visual.joint_query": "R4",
}
for _portable in (
    "portable.pdf", "portable.docx", "portable.pptx", "portable.xlsx",
    "portable.eml", "portable.ics",
):
    _RESOLUTION_BY_EXTRACTOR[_portable] = "R1"


def resolution(extractor):
    """Return the declared fidelity tier; unknown producer contracts fail closed."""
    if not isinstance(extractor, str):
        return "unknown"
    return _RESOLUTION_BY_EXTRACTOR.get(extractor, "unknown")


def _quote_key(text):
    """Normalize extraction-only typography while preserving words and case."""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(str.maketrans({
        "“": '"', "”": '"', "„": '"', "‟": '"',
        "‘": "'", "’": "'", "‚": "'", "‛": "'",
    }))
    return " ".join(text.split())


def assess(claim_type, evidence, quote=None):
    if claim_type not in CLAIM_TYPES:
        raise FileMemError("Unknown claim type.", "invalid_tool", 2)
    if quote is not None and (not isinstance(quote, str) or not quote.strip() or len(quote) > 1000):
        raise FileMemError("A support quote must contain 1–1000 characters.", "invalid_tool", 2)
    capable = bool(evidence) and all(claim_type in item.certifies for item in evidence)
    reasons = []
    if not evidence:
        reasons.append("missing_support")
    elif not capable:
        reasons.append("representation_mismatch")
    # PDF line wrapping and typographic quote glyphs vary across extraction and
    # model serialization. Normalize only Unicode canonical form, quote glyphs
    # and whitespace; preserve case, words, digits and other punctuation. This
    # certifies text presence only, not the truth of its assertions.
    quote_matches = bool(quote) and any(
        _quote_key(quote) in _quote_key(item.text) for item in evidence
    )
    if claim_type == "TEXT-VERBATIM" and not quote_matches:
        reasons.append("missing_quote" if quote is None else "quote_not_found")
    if claim_type == "AGGREGATE":
        reasons.append("set_coverage_unverified")
    return {
        "claim_type": claim_type, "representation_ready": capable,
        "status": "unmet" if reasons else "supported_quote" if claim_type == "TEXT-VERBATIM" else "representation_ready",
        "reasons": reasons, "quote_verified": bool(capable and quote_matches and claim_type == "TEXT-VERBATIM"),
        "semantic_support": "not_verified", "policy_version": POLICY_VERSION,
        "coverage": "Representation capability and exact text presence after Unicode/whitespace normalization only; not factual truth, semantic entailment, complete task coverage or independent corroboration.",
    }
