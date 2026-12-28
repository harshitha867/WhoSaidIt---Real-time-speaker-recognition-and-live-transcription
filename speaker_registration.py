
from pathlib import Path
import torch
from speechbrain.inference.speaker import EncoderClassifier

# Model location
MODEL_PATH = "models/spkrec-ecapa-voxceleb"

# Folder to store speaker embeddings
DATA_DIR = Path("data/embeddings")
DATA_DIR.mkdir(parents=True, exist_ok=True)

print("Loading speaker recognition model...")

classifier = EncoderClassifier.from_hparams(
    source=MODEL_PATH,
    savedir=MODEL_PATH,
    run_opts={"device": "cpu"}
)

print("Model loaded!")


def register_speaker(name, audio_path):

    # Load the person's voice recording
    signal = classifier.load_audio(audio_path)

    # Generate speaker embedding
    embedding = classifier.encode_batch(
        signal.unsqueeze(0)
    )

    # Save embedding locally
    file_path = DATA_DIR / f"{name}.pt"

    torch.save(embedding.squeeze().detach().cpu(), file_path)

    print(f"\nSpeaker '{name}' registered successfully!")
    print(f"Saved at: {file_path}")


if __name__ == "__main__":

    speaker_name = input("Enter speaker name: ")
    audio_file = input("Enter audio filename: ")

    register_speaker(speaker_name, audio_file)
