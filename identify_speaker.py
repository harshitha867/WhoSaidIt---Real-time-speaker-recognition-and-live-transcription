
from pathlib import Path
import torch
import torch.nn.functional as F
from speechbrain.inference.speaker import EncoderClassifier

MODEL_PATH = "models/spkrec-ecapa-voxceleb"
DATA_DIR = Path("data/embeddings")

# Temporary threshold for initial testing
SIMILARITY_THRESHOLD = 0.50

print("Loading speaker recognition model...")

classifier = EncoderClassifier.from_hparams(
    source=MODEL_PATH,
    savedir=MODEL_PATH,
    run_opts={"device": "cpu"}
)

print("Model loaded!")


def identify_speaker(audio_path):

    signal = classifier.load_audio(audio_path)

    query_embedding = classifier.encode_batch(
        signal.unsqueeze(0)
    ).squeeze()

    best_speaker = None
    best_score = -1

    print("\nSpeaker comparison results:")

    for file in DATA_DIR.glob("*.pt"):

        stored_embedding = torch.load(
            file,
            map_location="cpu",
            weights_only=True
        )

        score = F.cosine_similarity(
            query_embedding,
            stored_embedding,
            dim=0
        ).item()

        print(f"{file.stem}: {score:.4f}")

        if score > best_score:
            best_score = score
            best_speaker = file.stem

    if best_score >= SIMILARITY_THRESHOLD:
        identified = best_speaker
    else:
        identified = "Unknown"
    
    print("\nIdentified speaker:", identified)
    print("Best similarity score:", round(best_score, 4))

    return identified, best_score

if __name__ == "__main__":

    audio_file = input("Enter audio filename: ")
    identify_speaker(audio_file)
