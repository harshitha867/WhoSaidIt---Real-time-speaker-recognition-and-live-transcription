# WhoSaidIt? – Real-Time Speaker Recognition and Live Transcription

## Overview

WhoSaidIt? is an offline, real-time speaker recognition and speech transcription application developed using Python and Streamlit.

The system captures audio through a microphone, detects speech activity, identifies registered speakers using voice embeddings, and converts spoken English into text with corresponding speaker labels.

Speakers can register their voices using an uploaded audio sample or a microphone recording. Voices that do not match registered speaker profiles are labelled as **Unknown**.

The application performs speech processing and inference locally using downloaded open-source models, without relying on paid cloud APIs.

## Demo Video

Watch the project demonstration to see speaker registration, real-time transcription, speaker identification and the application's interface.

**[Watch the WhoSaidIt? Demo](https://github.com/harshitha867/WhoSaidIt---Real-time-speaker-recognition-and-live-transcription/blob/main/demo/demo_video_final.mp4)**

## Key Features

- **Real-time transcription:** Converts spoken English into text.
- **Speaker recognition:** Identifies registered speakers using voice characteristics.
- **Unknown speaker detection:** Labels unrecognised voices as Unknown.
- **Speaker registration:** Supports registration through an uploaded WAV file or microphone recording.
- **Voice activity detection:** Detects speech and separates utterances from silence.
- **Live audio visualisation:** Displays microphone activity through an audio-reactive waveform.
- **Transcript export:** Supports exporting transcripts in TXT, CSV and SRT formats.
- **Offline processing:** Performs model inference locally after the initial setup and model downloads.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| User interface | Streamlit |
| Speech transcription | Faster-Whisper |
| Speaker recognition | SpeechBrain ECAPA-TDNN |
| Voice activity detection | Silero VAD |
| Deep learning framework | PyTorch |
| Microphone input | SoundDevice |
| Audio processing | NumPy, SciPy, SoundFile |

## Project Structure

```text
speaker-app/
│
├── app.py
├── requirements.txt
├── download_models.py
├── .gitignore
├── .gitattributes
├── README.md
│
├── demo/
│   └── demo_video.mp4
│
├── compare_speakers.py
├── identify_speaker.py
├── live_transcription.py
├── speaker_registration.py
├── transcribe_audio.py
│
├── test_microphone.py
├── test_speaker.py
├── test_transcription.py
└── test_vad.py
```

**Note:** The `models/` and `data/` directories are generated locally and excluded from the GitHub repository. Model weights are downloaded using `download_models.py`, while speaker embeddings and recordings are created during application use.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/harshitha867/WhoSaidIt---Real-time-speaker-recognition-and-live-transcription.git
cd WhoSaidIt---Real-time-speaker-recognition-and-live-transcription
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Ensure that compatible PyTorch and TorchAudio versions are installed.

## Model Download and Installation

The application uses pretrained models downloaded from Hugging Face.

Run the following command while connected to the internet:

```bash
python download_models.py
```

The script downloads the following models into the `models/` directory:

| Model | Source | Purpose |
|---|---|---|
| Faster-Whisper Small English | Systran/faster-whisper-small.en | Primary transcription |
| Faster-Whisper Base English | Systran/faster-whisper-base.en | Fallback transcription |
| ECAPA-TDNN | speechbrain/spkrec-ecapa-voxceleb | Speaker recognition |

The application prioritises the Small English model and falls back to the Base English model if the small model is unavailable.

## Running the Application

After installing the dependencies and downloading the required models, launch the application using:

```bash
streamlit run app.py
```

Open the local address displayed in the terminal, normally:

```text
http://localhost:8501
```

## Offline Operation

After the initial installation of dependencies and downloading the required pretrained models, the system performs audio processing, speaker recognition and speech transcription locally without requiring an internet connection.

## Testing

The repository includes separate scripts for testing individual components:

- `test_microphone.py` – Microphone input testing.
- `test_transcription.py` – Speech transcription testing.
- `test_speaker.py` – Speaker recognition testing.
- `test_vad.py` – Voice activity detection testing.
- `compare_speakers.py` – Comparing speaker embeddings.
- `identify_speaker.py` – Testing speaker identification.

## Known Limitations

- English is the currently supported transcription language.
- Transcription quality can be affected by background noise, overlapping speech and microphone quality.
- Speaker identification may be less reliable for very short or noisy voice samples.
- Unregistered or insufficiently matched voices are classified as Unknown.
- Processing speed depends on the available hardware and model selected.

## Project Status

Developed as an internship project demonstrating offline speech transcription, voice activity detection and speaker recognition using open-source machine learning models.
