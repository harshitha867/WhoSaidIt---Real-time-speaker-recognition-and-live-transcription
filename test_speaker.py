
from speechbrain.inference.speaker import EncoderClassifier
import torch

print("Loading speaker recognition model...")

classifier = EncoderClassifier.from_hparams(
    source="models/spkrec-ecapa-voxceleb",
    savedir="models/spkrec-ecapa-voxceleb",
    run_opts={"device": "cpu"}
)

print("Speaker recognition model loaded successfully!")

# Load the sample recording
signal = classifier.load_audio("sample.wav")

# Generate speaker embedding
embedding = classifier.encode_batch(signal.unsqueeze(0))

print("\nSpeaker embedding generated!")
print("Embedding shape:", embedding.shape)
print("\nSpeaker recognition test successful!")
