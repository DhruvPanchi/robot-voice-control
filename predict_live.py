import numpy as np
import sounddevice as sd
import tensorflow as tf

try:
    import soundfile as sf  # pip install soundfile
except ImportError:
    sf = None

try:
    from scipy.signal import resample_poly  # pip install scipy
except ImportError:
    resample_poly = None

from models import build_command_model  # adjust if your filename differs

# =======================
# Files / labels
# =======================
CMD_WEIGHTS = "speech_command.weights.h5"

LABELS = [
    "Background Noise",
    "Dhruv_down",
    "Dhruv_go",
    "Dhruv_left",
    "Dhruv_right",
]

# Model label -> simple command (Option 1)
MODEL_TO_SIMPLE = {
    "Dhruv_go": "go",
    "Dhruv_down": "down",
    "Dhruv_left": "left",
    "Dhruv_right": "right",
}

# =======================
# Audio settings
# =======================
TARGET_SR = 48000
DURATION = 1.0

FRAME_LENGTH = 255
FRAME_STEP = 128
TARGET_LEN = int(TARGET_SR * DURATION)

# Silence gate
RMS_SILENCE_THRESHOLD = 0.01

def softmax_np(x):
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / np.sum(ex)

def pad_or_trim(x, n):
    if len(x) < n:
        return np.pad(x, (0, n - len(x)))
    return x[:n]

def list_input_devices():
    print("\n🎛️ Input devices:")
    for i, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            print(f"  [{i}] {dev['name']} (default_sr={dev['default_samplerate']})")
    print()

def record_1s(device=None):
    dev = sd.query_devices(device, "input") if device is not None else sd.query_devices(None, "input")
    sr = int(dev["default_samplerate"])
    name = dev["name"]
    print(f"🎛️ Using mic: {name}")
    print(f"🎛️ Device SR: {sr}")

    n = int(sr * DURATION)
    audio = sd.rec(n, samplerate=sr, channels=1, dtype="float32", blocking=True, device=device)
    audio = np.squeeze(audio)
    return audio, sr

def resample_to_target(x, sr):
    if sr == TARGET_SR:
        return x.astype(np.float32)

    if resample_poly is None:
        print("❌ Need resampling but scipy not installed.")
        print("Run: pip install scipy")
        return None

    print(f"🔁 Resampling {sr} Hz → {TARGET_SR} Hz")
    return resample_poly(x, TARGET_SR, sr).astype(np.float32)

def make_spectrogram_mode_c(wave_48k):
    """
    MODE C (matches your model best): raw STFT magnitude only.
    No log, no divide-by-max.
    """
    wave_48k = pad_or_trim(wave_48k, TARGET_LEN)
    wf = tf.convert_to_tensor(wave_48k, dtype=tf.float32)

    spec = tf.signal.stft(wf, frame_length=FRAME_LENGTH, frame_step=FRAME_STEP)
    spec = tf.abs(spec)               # (374, 129) raw magnitude
    spec = spec[..., tf.newaxis]      # (374, 129, 1)
    return spec

def main():
    print("📦 Building model...")
    model = build_command_model()

    print("📥 Loading weights...")
    model.load_weights(CMD_WEIGHTS)
    print("✅ Ready.\n")

    list_input_devices()
    device = None
    choice = input("Use a specific mic device index? (press ENTER for default): ").strip()
    if choice != "":
        try:
            device = int(choice)
        except ValueError:
            print("Invalid input, using default device.")
            device = None

    print("\nPress ENTER to record 1 second (Ctrl+C to quit).")

    while True:
        input("\n▶ ENTER to record...")

        audio, sr = record_1s(device=device)

        absmax = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(audio**2) + 1e-12))
        print(f"🎧 Raw stats: absmax={absmax:.4f}  rms={rms:.4f}  mean={float(np.mean(audio)):.4f}")

        if sf is not None:
            sf.write("last_recording.wav", audio, sr)
            print("💾 Saved: last_recording.wav")

        if rms < RMS_SILENCE_THRESHOLD:
            print(f"🟡 RMS below threshold ({RMS_SILENCE_THRESHOLD}). Forcing: Background Noise")
            print("➡️ Simple command: (none)")
            continue

        audio_48k = resample_to_target(audio, sr)
        if audio_48k is None:
            continue

        spec = make_spectrogram_mode_c(audio_48k)
        X = spec[tf.newaxis, ...]

        logits = model.predict(X, verbose=0)[0]
        probs = softmax_np(logits)

        best = int(np.argmax(probs))
        pred_label = LABELS[best]
        pred_prob = float(probs[best])

        simple_cmd = MODEL_TO_SIMPLE.get(pred_label, None)

        print("\n🤖 Model label:", pred_label, "| prob:", round(pred_prob, 3))
        if simple_cmd is None:
            print("➡️ Simple command: (none)")
        else:
            print("➡️ Simple command:", simple_cmd)

        top2 = np.argsort(probs)[::-1][:2]
        print("Top-2:")
        for idx in top2:
            print(f"  {LABELS[int(idx)]:20s}: {float(probs[int(idx)]):.4f}")

if __name__ == "__main__":
    main()
