"""The speech in a video, linked to its sparse visual map."""

from pathlib import Path

from filemem.agent.service import RunService
from filemem.ingestion.portable.media import transcript_result


class Soundtrack(RunService):
    """The speech in a video, linked to its sparse visual map."""

    @property
    def mode(self):
        """Off, vad (find speech only) or transcribe.

        A configured speech model enables transcription of videos that are
        looked at, even when audio processing during ingestion is off.
        """
        mode = self.run.settings.get("ingestion.audio.mode", "off")
        if mode == "off" and self.run.settings.get("models.asr.backend") in {"builtin", "api"}:
            return "transcribe"
        return mode

    def attach(self, visual, source_id, path):
        """Add the stored or newly produced speech of a video to its visual result."""
        mode = self.mode
        if mode == "off":
            visual["audio_transcript"] = {
                "mode": "audio", "status": "not_requested", "observations": [],
                "warnings": ["Audio processing is configured off."],
            }
            return
        transcribes = mode == "transcribe"
        producer = "builtin.asr.portable.video" if transcribes else "builtin.vad.portable.video"
        speech = self.run.audio.stored(source_id, path, producer)
        if speech is None:
            speech = self._listen(source_id, path, producer, transcribes)
        visual["audio_transcript" if transcribes else "audio_vad"] = speech

    def _listen(self, source_id, path, producer, transcribes):
        if transcribes:
            self.run.audio.authorize(source_id)
            process = self.run.audio._run_transcription
        else:
            process = self.run.audio._run_voice_detection
        # Finding speech is local; the audio runner admits transcription from
        # the speech chunks that it actually finds.
        self.run.check(rehash=True)
        speech = transcript_result(process(
            Path(path), self.run.audio.full_file_options(),
            settings=self.run.settings, source_id=source_id,
        ))
        if speech.get("observations"):
            speech = self.run.observation_store.register(source_id, path, speech, producer)
        return speech
