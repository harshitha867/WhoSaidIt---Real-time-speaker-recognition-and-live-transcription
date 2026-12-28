"""Download the speech models once into the models/ folder.

Run this while online. After it finishes, the app can work offline.
"""

from pathlib import Path

from huggingface_hub import snapshot_download

MODELS_DIR = Path(__file__).parent / "models"

MODELS = {
    "faster-whisper-base.en": "Systran/faster-whisper-base.en",
    "faster-whisper-small.en": "Systran/faster-whisper-small.en",
    "spkrec-ecapa-voxceleb": "speechbrain/spkrec-ecapa-voxceleb",
}


def main() -> None:
    """Download each model into its own folder."""
    for folder, repo_id in MODELS.items():
        print(f"Downloading {repo_id} ...")
        snapshot_download(repo_id=repo_id, local_dir=MODELS_DIR / folder)
        print(f"Saved to models/{folder}")
    print("All models downloaded.")


if __name__ == "__main__":
    main()