from faster_whisper import WhisperModel

MODEL_PATH = "models/faster-whisper-base.en"

print("Loading Whisper model...")

whisper_model = WhisperModel(
    MODEL_PATH,
    device="cpu",
    compute_type="int8"
)

print("Whisper model loaded successfully!")