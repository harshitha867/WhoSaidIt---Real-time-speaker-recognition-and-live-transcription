import soundfile as sf
import torch
from silero_vad import load_silero_vad, get_speech_timestamps
from faster_whisper import WhisperModel

import os
import torch.nn.functional as F
from speechbrain.inference.speaker import EncoderClassifier

# Load VAD model
model = load_silero_vad()

whisper_model = WhisperModel(
    "models/faster-whisper-base.en",
    device="cpu",
    compute_type="int8"
)

speaker_model = EncoderClassifier.from_hparams(
    source="models/spkrec-ecapa-voxceleb",
    savedir="models/spkrec-ecapa-voxceleb",
    run_opts={"device": "cpu"}
)

# Read audio file
audio, sample_rate = sf.read("sample.wav")

# Convert to mono if necessary
if audio.ndim > 1:
    audio = audio.mean(axis=1)

# Resample audio from 48 kHz to 16 kHz
import scipy.signal

audio = scipy.signal.resample_poly(audio, 1, 3)

audio = torch.tensor(audio, dtype=torch.float32)

# Detect speech
timestamps = get_speech_timestamps(
    audio,
    model,
    sampling_rate=16000
)

print("Detected speech segments:")

speech_segments = []

for i, segment in enumerate(timestamps):

    start = segment["start"]
    end = segment["end"]

    # Extract the speech portion
    speech_audio = audio[start:end]

    speech_segments.append(speech_audio)

    duration = len(speech_audio) / 16000

    print(f"Segment {i + 1}")
    print("Start:", start / 16000, "seconds")
    print("End:", end / 16000, "seconds")
    print("Duration:", round(duration, 2), "seconds")
    print("--------------------")

print("Total extracted segments:", len(speech_segments))

def identify_speaker(audio):

    query_embedding = speaker_model.encode_batch(
        audio.unsqueeze(0)
    ).squeeze()

    best_speaker = None
    best_score = -1

    embeddings_dir = "data/embeddings"

    for file in os.listdir(embeddings_dir):

        if file.endswith(".pt"):

            stored_embedding = torch.load(
                os.path.join(embeddings_dir, file),
                map_location="cpu",
                weights_only=True
            )

            score = F.cosine_similarity(
                query_embedding,
                stored_embedding,
                dim=0
            ).item()

            if score > best_score:
                best_score = score
                best_speaker = file.replace(".pt", "")

    if best_score >= 0.50:
        return best_speaker, best_score

    return "Unknown", best_score

print("\nSpeaker-labelled Transcriptions:")

for i, speech_audio in enumerate(speech_segments):

    # Identify speaker
    speaker, similarity = identify_speaker(speech_audio)

    # Transcribe speech
    segments, info = whisper_model.transcribe(
        speech_audio.numpy(),
        language="en",
        beam_size=5,
        vad_filter=False,
        temperature=0.0
    )

    transcript = " ".join(
        segment.text.strip() for segment in segments
    )

    print(f"\nSegment {i + 1}")
    print("Speaker:", speaker)
    print("Similarity:", round(similarity, 4))
    print("Transcript:", transcript)