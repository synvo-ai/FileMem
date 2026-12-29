# Bundled speech models

`silero_vad.onnx` is the voice-activity model of
[Silero VAD](https://github.com/snakers4/silero-vad) 6.2.1, unchanged, under the
MIT licence in `SILERO-LICENSE.txt`.
SHA-256: `1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3`.
Set `ingestion.audio.vad_model_path` to use another copy of the same file.

`whisper_encoder_int8.onnx` is an INT8 ONNX export of the encoder of
[openai/whisper-tiny](https://huggingface.co/openai/whisper-tiny).
SHA-256: `bf45e9478042af8c1cc8ef679b0d0a51749a389b24c03eb85b69ced7a89bf8a4`.
The matching decoder and tokenizer are not bundled; they are downloaded and
checked the first time audio is transcribed.

Both digests are verified before a model is loaded.
