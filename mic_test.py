import sounddevice as sd
import soundfile as sf
import numpy as np

sr = 48000
duration = 1  # seconds
print("🎙️ Recording...")
audio = sd.rec(int(duration * sr), samplerate=sr, channels=1)
sd.wait()
sf.write("test.wav", np.squeeze(audio), sr)
print("✅ Saved test.wav")
