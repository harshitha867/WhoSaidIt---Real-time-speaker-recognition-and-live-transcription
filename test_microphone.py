
import sounddevice as sd
import soundfile as sf

duration = 5
sample_rate = 44100

print("Recording for 5 seconds. Speak now!")

audio = sd.rec(
    int(duration * sample_rate),
    samplerate=sample_rate,
    channels=1,
    dtype="float32",
    device=1
)

sd.wait()

sf.write("microphone_test.wav", audio, sample_rate)

print("Recording completed!")
print("Saved as microphone_test.wav")
print("Audio shape:", audio.shape)
print("Sample rate:", sample_rate)
print("Duration:", len(audio) / sample_rate, "seconds")
