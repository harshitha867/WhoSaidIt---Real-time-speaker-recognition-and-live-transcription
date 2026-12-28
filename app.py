"""Offline real-time speaker recognition and live transcription (Streamlit)."""

import os

os.environ["HF_HUB_OFFLINE"] = "1"  # must be set before the model libraries load

import csv
import html
import io
import queue
import random
import re
import threading
import time
from collections import deque
from math import gcd
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
import streamlit as st
import torch
import torch.nn.functional as F
from faster_whisper import WhisperModel
from scipy.signal import resample_poly
from silero_vad import get_speech_timestamps, load_silero_vad
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
VOICES = ROOT / "data" / "embeddings"
VOICES.mkdir(parents=True, exist_ok=True)

SR = 16_000
FRAME = 512  # samples per voice-detection step (32 ms)
PRE_FRAMES = 8  # audio kept from just before speech starts
SILENCE_FRAMES = 22  # about 0.7 s of quiet ends a sentence
MAX_FRAMES = 375  # about 12 s: force a cut in long speech
MIN_VOICED = 10  # ignore clicks shorter than about 0.3 s
THRESHOLD = 0.40  # weaker voice matches are "Unknown"
MARGIN = 0.05  # best voice must beat the second best by this much


# ---------- speakers ----------
def load_people():
    return {
        p.stem: torch.load(p, map_location="cpu", weights_only=True)
        for p in sorted(VOICES.glob("*.pt"))
    }


def display(name):
    return name.replace("_", " ").title()


class Engine:
    """Models plus the two background threads. No Streamlit calls in here."""

    def __init__(self):
        size = "small.en"
        if not (MODELS / f"faster-whisper-{size}" / "model.bin").exists():
            size = "base.en"
        self.model_name = size
        self.whisper = WhisperModel(
            str(MODELS / f"faster-whisper-{size}"),
            device="cpu",
            compute_type="int8",
            local_files_only=True,
        )
        ecapa = (MODELS / "spkrec-ecapa-voxceleb").as_posix()
        self.speaker = EncoderClassifier.from_hparams(
            source=ecapa,
            savedir=(MODELS / "speechbrain-cache").as_posix(),
            overrides={"pretrained_path": ecapa},
            local_strategy=LocalStrategy.COPY,
            run_opts={"device": "cpu"},
        )
        self.vad = load_silero_vad()  # used only by the live thread
        self.file_vad = load_silero_vad()  # used to strip silence from clips
        self.stream = None
        self.threads = []
        self.levels, self.last_audio = deque(maxlen=40), 0.0  # for the waveform
        self.rows, self.live, self.partial, self.error = [], [], "", ""

    # ----- recognition -----
    def embed(self, audio):
        with torch.inference_mode():
            vector = self.speaker.encode_batch(torch.from_numpy(audio).unsqueeze(0))
        return F.normalize(vector.squeeze(), dim=0)

    def voiced_part(self, audio):
        """Drop silence and pauses, which blur a voice comparison."""
        spans = get_speech_timestamps(
            torch.from_numpy(audio), self.file_vad, sampling_rate=SR)
        parts = [audio[s["start"]:s["end"]] for s in spans]
        return np.concatenate(parts) if parts else audio[:0]

    def enroll(self, audio):
        """Average many 3-second pieces into one steadier voice print."""
        voice = self.voiced_part(audio)
        if len(voice) < 8 * SR:
            return None, 0.0
        pieces = torch.stack([
            self.embed(voice[i:i + 3 * SR])
            for i in range(0, len(voice) - 3 * SR + 1, 3 * SR // 2)])
        centre = F.normalize(pieces.mean(dim=0), dim=0)
        return centre, float((pieces @ centre).mean())

    def identify(self, audio):
        people = load_people()
        if not people:
            return "Unknown", 0.0, ""
        voice = self.voiced_part(audio)
        if len(voice) < 0.8 * SR:  # too short to judge a voice
            return "Unknown", 0.0, ""
        query = self.embed(voice)
        scores = sorted(
            ((float(query @ v), name) for name, v in people.items()), reverse=True
        )
        best, name = scores[0]
        unsure = len(scores) > 1 and best - scores[1][0] < MARGIN
        if best < THRESHOLD or unsure:
            return "Unknown", best, display(name)
        return display(name), best, display(name)

    def text_of(self, audio, beam):
        segments, _ = self.whisper.transcribe(
            audio,
            language="en",
            beam_size=beam,
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        return " ".join(s.text.strip() for s in segments if s.no_speech_prob < 0.6)

    def recognise(self, audio, start, end, previous=None):
        text = self.text_of(audio, beam=5)
        if not text:
            return None
        name, score, closest = self.identify(audio)
        # A weaker match still counts if the same person was just speaking.
        if (name == "Unknown" and previous and previous["speaker"] != "Unknown"
                and start - previous["end"] <= 1.0
                and closest == previous["speaker"]
                and score >= THRESHOLD - 0.12):
            name = previous["speaker"]
        return {"start": round(start, 2), "end": round(end, 2), "speaker": name,
                "text": text, "delay": None}

    # ----- live session -----
    @property
    def busy(self):
        return any(t.is_alive() for t in self.threads)

    def start(self):
        if self.busy:
            return
        self.rows, self.live, self.partial, self.error = [], [], "", ""
        self.vad.reset_states()
        self.levels.clear()
        self.last_audio = time.monotonic()
        self.audio_q, self.final_q = queue.Queue(), queue.Queue()
        self.stopping = threading.Event()
        self.stream = sd.InputStream(
            samplerate=SR, channels=1, dtype="float32",
            blocksize=FRAME, callback=self._capture,
        )
        self.threads = [
            threading.Thread(target=self._segment, daemon=True),
            threading.Thread(target=self._transcribe, daemon=True),
        ]
        for thread in self.threads:
            thread.start()
        self.stream.start()

    def stop(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
            self.stopping.set()

    def _capture(self, indata, frames, when, status):
        chunk = indata[:, 0].copy()
        self.last_audio = time.monotonic()
        self.levels.append(float(np.sqrt(np.mean(chunk**2))))  # loudness (RMS)
        self.audio_q.put((chunk, self.last_audio))

    def _segment(self):
        """Cut the microphone stream into sentences at pauses."""
        before, speech = deque(maxlen=PRE_FRAMES), []
        quiet = voiced = count = 0
        start = last_voice = 0.0

        def flush():
            if speech and voiced >= MIN_VOICED:
                self.final_q.put((np.concatenate(speech), start,
                                  count * FRAME / SR, last_voice))
            speech.clear()
            before.clear()
            self.live = []

        try:
            while not (self.stopping.is_set() and self.audio_q.empty()):
                try:
                    frame, heard_at = self.audio_q.get(timeout=0.1)
                except queue.Empty:
                    continue
                with torch.inference_mode():
                    prob = self.vad(torch.from_numpy(frame), SR).item()
                count += 1
                if not speech:
                    if prob < 0.5:
                        before.append(frame)
                        continue
                    start = (count - 1 - len(before)) * FRAME / SR
                    speech.extend([*before, frame])
                    quiet, voiced, last_voice = 0, 1, heard_at
                else:
                    speech.append(frame)
                    if prob >= 0.35:
                        quiet, voiced, last_voice = 0, voiced + 1, heard_at
                    else:
                        quiet += 1
                self.live = list(speech)
                if quiet >= SILENCE_FRAMES or len(speech) >= MAX_FRAMES:
                    flush()
            flush()
        except Exception as exc:
            self.error = f"Voice detection failed: {exc}"
        finally:
            self.final_q.put(None)

    def _transcribe(self):
        """Finished sentences first; otherwise preview the one being spoken."""
        last_preview = 0.0
        while True:
            try:
                try:
                    item = self.final_q.get(timeout=0.1)
                except queue.Empty:
                    speech = self.live
                    if len(speech) * FRAME > SR and time.monotonic() - last_preview > 1:
                        self.partial = self.text_of(np.concatenate(speech), beam=1)
                        last_preview = time.monotonic()
                    continue
                if item is None:
                    break
                audio, start, end, spoke_at = item
                row = self.recognise(audio, start, end,
                                     self.rows[-1] if self.rows else None)
                if row:
                    row["delay"] = round(time.monotonic() - spoke_at, 2)
                    self.rows.append(row)
                self.partial = ""
            except Exception as exc:
                self.error = f"Transcription failed: {exc}"
        self.partial = ""


# ---------- files and export ----------
def read_wav(file):
    audio, rate = sf.read(file, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != SR:
        g = gcd(rate, SR)
        audio = resample_poly(audio, SR // g, rate // g)
    return audio.astype(np.float32)


def srt_time(seconds):
    ms = int(seconds * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


CSS = """<style>
[data-testid="stMain"]{background:#0B0C0F}
.block-container{max-width:800px;margin-top:2rem;padding:1.2rem 1.5rem 2rem;background:#111318;border-radius:18px}
[data-testid="stHeader"]{display:none}
[data-testid="stAppDeployButton"],[data-testid="stSidebarHeader"],[data-testid="stExpandSidebarButton"],#MainMenu,footer{display:none}
[data-stale="true"]{opacity:1!important}
hr{margin:0;border-color:#363943}
.hero{text-align:center;padding-top:1rem;font-size:1.25rem;font-weight:600}
.muted{color:#A5A8B1;font-size:.9rem}
.wave{display:flex;align-items:center;justify-content:center;gap:4px;height:100px;margin:2rem 0 1.5rem}
.wave i{width:4px;border-radius:4px;background:#E45B6A}
.wave.idle i{opacity:.75}
.st-key-speakers{background:#1B1D23;border-radius:16px}
[class*="st-key-live_"],[class*="st-key-file_"]{margin-top:1.2rem}
.status{text-align:center;padding-bottom:1.8rem}
.status span{background:#14291F;color:#3ECF7A;border-radius:99px;padding:4px 12px;font-size:.8rem}
.status span.off{background:#2B2E37;color:#A5A8B1}
.status span.warn{background:#322814;color:#D9A857}
.st-key-start button,.st-key-stop button,[class*="st-key-live_"] button,[class*="st-key-file_"] button{border:0;border-radius:99px;min-height:2rem;background:#2B2E37}
.st-key-start button{background:#14291F;color:#3ECF7A}
.chat{display:flex;flex-direction:column-reverse;max-height:430px;overflow-y:auto;background:#22252D;border-radius:12px;padding:4px 12px}
.msg{padding:12px 0;border-bottom:1px solid #363943}
.chat>.msg:first-child{border:0}
[data-testid="stFileUploaderDropzone"]{flex-direction:column;justify-content:center;border:1px dashed #555966;background:transparent;padding:1.2rem}
[data-testid="stSidebarUserContent"]{padding-top:1.2rem}
</style>"""


def colour_of(name):
    names = [display(p) for p in load_people()]
    palette = ["#E45B6A", "#6FA8DC", "#7FBF8E", "#D9A857", "#B08BD9"]
    return palette[names.index(name) % 5] if name in names else "#A5A8B1"


def person_icon(name):
    return (f'<svg width="18" height="18" viewBox="0 0 24 24" '
            f'fill="{colour_of(name)}" style="vertical-align:-3px;'
            'margin-right:8px"><circle cx="12" cy="8" r="4"/>'
            '<path d="M4 21c0-5 4-7 8-7s8 2 8 7z"/></svg>')


def show_transcript(rows, key, partial="", downloads=True):
    merged = []
    for r in rows:
        if merged and merged[-1][0] == r["speaker"]:
            merged[-1][1] += " " + r["text"]
        else:
            merged.append([r["speaker"], r["text"]])
    cards = [
        f'<div class="msg">{person_icon(n)}'
        f'<b style="color:{colour_of(n)}">{html.escape(n)}</b>'
        f'<br>{html.escape(t)}</div>' for n, t in merged]
    if partial:
        cards.append(f'<div class="msg muted">{html.escape(partial)} …</div>')
    if not cards:
        cards = ['<div class="msg muted">The conversation will appear here.</div>']
    # reversed order plus column-reverse keeps the newest message in view
    st.markdown(f'<div class="chat">{"".join(cards[::-1])}</div>',
                unsafe_allow_html=True)
    if not rows or not downloads:
        return
    txt = "\n".join(f"{n}: {t}" for n, t in merged)
    srt = "\n".join(
        f"{i}\n{srt_time(r['start'])} --> {srt_time(r['end'])}\n"
        f"{r['speaker']}: {r['text']}\n" for i, r in enumerate(rows, 1))
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    for col, ext, data in zip(st.columns([3, 1.2, 1.2, 1.2])[1:],
                              ("txt", "csv", "srt"),
                              (txt, table.getvalue(), srt)):
        col.download_button(f"Export {ext.upper()}", data, f"transcript.{ext}",
                            key=f"{key}_{ext}", on_click="ignore",
                            width="stretch")


# ---------- page ----------
st.set_page_config(page_title="WhoSaidIt?", page_icon="🎙️", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading offline models...")
def get_engine():
    return Engine()


try:
    engine = get_engine()
except Exception as exc:
    st.error("Could not load the models. Run download_models.py first.")
    st.caption(str(exc))
    st.stop()

running = engine.stream is not None
try:
    microphone = sd.query_devices(kind="input")["name"]
except Exception:
    microphone = None


def register(name, upload):
    """upload is a WAV file, or None to record from the microphone."""
    safe = re.sub(r"[^a-z0-9_-]+", "_", name.lower()).strip("_-")
    if not safe:
        return st.warning("Enter a speaker name first.")
    if (VOICES / f"{safe}.pt").exists():
        return st.warning("Already registered. Remove the speaker to redo it.")
    try:
        if upload is None:
            with st.spinner("Keep talking for 20 seconds..."):
                audio = sd.rec(20 * SR, samplerate=SR, channels=1,
                               dtype="float32")
                sd.wait()
            audio = audio[:, 0]
        else:
            audio = read_wav(upload)
        voice, steadiness = engine.enroll(audio)
        if voice is None:
            return st.warning("Under 8 seconds of speech was heard. Try again.")
        alike = [display(n) for n, v in load_people().items()
                 if float(v @ voice) > 0.6]
        torch.save(voice, VOICES / f"{safe}.pt")
        st.success(f"{display(safe)} is registered.")
        if steadiness < 0.6:
            st.warning("The sample may be noisy. Consider recording it again.")
        if alike:
            st.warning(f"Sounds very close to {', '.join(alike)}.")
    except Exception as exc:
        st.error(f"Registration failed: {exc}")


@st.dialog("Remove speaker?")
def confirm_remove(person):
    st.write(f"{display(person)}'s saved voice will be deleted.")
    if st.button("Remove", type="primary"):
        (VOICES / f"{person}.pt").unlink(missing_ok=True)
        st.rerun()


st.session_state.setdefault("panel", True)


def toggle_panel():
    st.session_state.panel = not st.session_state.panel


toggle, brand, badge = st.columns([0.7, 6.5, 1.8], vertical_alignment="center")
brand.markdown("## :primary[:material/graphic_eq:] WhoSaidIt?")
badge.markdown(":green-badge[Runs offline]")
toggle.button(":material/left_panel_close:" if st.session_state.panel
              else ":material/left_panel_open:", key="toggle", type="tertiary",
              help="Show or hide speakers", on_click=toggle_panel)
st.divider()

if st.session_state.panel:
    st.markdown("<style>.block-container{max-width:1150px}</style>",
                unsafe_allow_html=True)
    panel, page = st.columns([1, 2], gap="medium")
    with panel.container(border=True, key="speakers"):
        st.markdown("**Speaker management**")
        st.caption("REGISTER A NEW SPEAKER")
        name = st.text_input("Speaker name", placeholder="Enter name...")
        upload = st.file_uploader("Upload voice sample", type=["wav"],
                                  label_visibility="collapsed")
        if st.button("Register speaker", type="primary", width="stretch",
                     disabled=engine.busy or not upload):
            register(name, upload)
        if st.button("or record 20 seconds instead", type="tertiary",
                     width="stretch", disabled=engine.busy or not microphone):
            register(name, None)
        st.divider()
        people = load_people()
        st.markdown(f"**Registered speakers ({len(people)})**")
        for person in people:
            label, more = st.columns([5, 1], vertical_alignment="center")
            label.markdown(person_icon(display(person))
                           + html.escape(display(person)),
                           unsafe_allow_html=True)
            if more.button(":material/more_horiz:", key=f"rm_{person}",
                           type="tertiary", help="Remove speaker",
                           disabled=engine.busy):
                confirm_remove(person)
if not st.session_state.panel:
    page = st.container()

with page:
    st.markdown(
        '<div class="hero">A Real-time speaker recognition and transcription</div>',
        unsafe_allow_html=True)


    @st.fragment(run_every="0.3s" if running else None)
    def waveform():
        live = engine.stream is not None
        silent_mic = live and time.monotonic() - engine.last_audio > 1
        if live:  # bar heights follow the real microphone loudness
            levels = [] if silent_mic else list(engine.levels)[-30:]
            levels = [0.0] * (30 - len(levels)) + levels
            top = max(0.04, *levels)  # quiet microphones still move the bars
            bars = "".join(
                f'<i style="height:{6 + (v / top) ** 0.7 * 88:.0f}px"></i>'
                for v in levels)
        else:  # decorative wave; a fixed seed stops it jumping on each refresh
            shape = random.Random(7)
            bars = "".join(
                f'<i style="height:{shape.randint(14, 90)}px;"></i>'
                for _ in range(30))
        style, text = (
            ("warn", "Microphone not responding") if silent_mic else
            ("", "Listening to microphone") if live else
            ("off", "Microphone ready") if microphone else
            ("warn", "Connect microphone"))
        st.markdown(
            f'<div class="wave{"" if live else " idle"}">{bars}</div>'
            f'<div class="status"><span class="{style}">{text}</span></div>',
            unsafe_allow_html=True)


    waveform()

    # callbacks run before the page redraws, so button states are never stale
    def start_session():
        try:
            engine.start()
        except Exception as exc:
            engine.stop()
            engine.error = f"Could not open the microphone: {exc}"

    def stop_session():
        engine.stop()
        for thread in engine.threads:  # finish the last sentence
            thread.join()

    _, start_col, stop_col, _ = st.columns([2, 1.2, 1.2, 2])
    start_col.button("Start session", key="start", width="stretch",
                     on_click=start_session,
                     disabled=engine.busy or not microphone)
    stop_col.button("Stop session", key="stop", width="stretch",
                    on_click=stop_session)

    st.divider()
    st.markdown("**Live transcript**")


    @st.fragment(run_every="1s" if running else None)
    def conversation():
        if engine.error:
            st.error(engine.error)
        show_transcript(engine.rows, "live", engine.partial, not engine.busy)


    conversation()

    with st.expander("Transcribe a recorded WAV file"):
        test = st.file_uploader("Recording", type=["wav"], key="test_wav")
        if st.button("Transcribe file", disabled=engine.busy or not test):
            with st.spinner("Working..."):
                audio = read_wav(test)
                spans = get_speech_timestamps(
                    torch.from_numpy(audio), engine.file_vad, sampling_rate=SR,
                    min_silence_duration_ms=600, speech_pad_ms=200,
                    max_speech_duration_s=12)
                rows = []
                for s in spans:
                    row = engine.recognise(
                        audio[s["start"]:s["end"]], s["start"] / SR,
                        s["end"] / SR, rows[-1] if rows else None)
                    if row:
                        rows.append(row)
                st.session_state.file_rows = rows
        if st.session_state.get("file_rows"):
            show_transcript(st.session_state.file_rows, "file")
