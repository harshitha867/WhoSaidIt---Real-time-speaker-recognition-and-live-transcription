
from speechbrain.inference.speaker import EncoderClassifier
import torch.nn.functional as F

print("Loading speaker recognition model...")

classifier = EncoderClassifier.from_hparams(
    source="models/spkrec-ecapa-voxceleb",
    savedir="models/spkrec-ecapa-voxceleb",
    run_opts={"device": "cpu"}
)

# Load audio recordings
voice1 = classifier.load_audio("sample.wav")
voice2 = classifier.load_audio("speaker2.wav")

# Generate embeddings
embedding1 = classifier.encode_batch(voice1.unsqueeze(0))
embedding2 = classifier.encode_batch(voice2.unsqueeze(0))

# Same speaker comparison
same_score = F.cosine_similarity(
    embedding1.squeeze(),
    embedding1.squeeze(),
    dim=0
)

# Different speaker comparison
different_score = F.cosine_similarity(
    embedding1.squeeze(),
    embedding2.squeeze(),
    dim=0
)

print("\nSpeaker Comparison Results")
print("--------------------------")

print("Same speaker score:", round(same_score.item(), 4))
print("Different speaker score:", round(different_score.item(), 4))
