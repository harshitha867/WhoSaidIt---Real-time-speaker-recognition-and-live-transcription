
from faster_whisper import WhisperModel

# Load the locally downloaded model
model = WhisperModel(
    "models/faster-whisper-base.en",
    device="cpu",
    compute_type="int8"
)

# Transcribe the audio recording
print("Transcribing your recording...")

segments, info = model.transcribe(
    "sample.wav",
    beam_size=5
)

print("\nDetected language:", info.language)
print("\nTranscription:")

for segment in segments:
    print(f"[{segment.start:.2f}s - {segment.end:.2f}s] {segment.text}")
    
print("\nTranscription completed!")
