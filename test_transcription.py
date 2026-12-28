
from faster_whisper import WhisperModel

# Load the downloaded model
model_path = "models/faster-whisper-base.en"

print("Loading Whisper model...")

model = WhisperModel(
    model_path,
    device="cpu",
    compute_type="int8"
)

print("Model loaded successfully!")
print("Whisper is ready for transcription.")
