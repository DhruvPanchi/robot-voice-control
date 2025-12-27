import time
import numpy as np
import sounddevice as sd
import tensorflow as tf

try:
    from scipy.signal import resample_poly  # pip install scipy
except ImportError:
    resample_poly = None

import requests  # pip install requests

from models import build_command_model  # change if your file name differs

# =======================
# ESP32 Settings
# =======================
ESP32_IP = "http://192.168.86.26"   # <-- CHANGE THIS to what Serial Monitor prints
ESP32_PATH = "/command"             # your Arduino uses server.on("/command", ...)
REQUEST_TIMEOUT_SEC = 2.0

# =======================
# Model / labels
# =======================
CMD_WEIGHTS = "speech_command.weights.h5"

LABELS = [
    "Background Noise",
    "Dhruv_down",
    "Dhruv_go",
    "Dhruv_left",
    "Dhruv_right",
]

# Send exactly what Arduino expects in lastCommand
MODEL_TO_ESP32_CMD = {
    "Dhruv_go": "Dhruv_go",
    "Dhruv_down": "Dhruv_down",
    "Dhruv_left": "Dhruv_left",
    "Dhruv_right": "Dhruv_right",
}

# Also print simple word (optional)
MODEL_TO_SIMPLE = {
    "Dhruv_go": "go",
    "Dhruv_down": "down",
    "Dhruv_left": "left",
    "Dhruv_right": "right",
}

# =======================
# Audio / preprocessing (MODE C)
# =======================
TARGET_SR = 48000
DURATION = 1.0

FRAME_LENGTH = 255
FRAME_STEP = 128
TARGET_LEN = int(TARGET_SR * DURATION)

# Silence gate (skip inference if too quiet)
RMS_SILENCE_THRESHOLD = 0.01

# Cooldown to avoid spamming robot
COOLDOWN_SEC = 0.8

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
    print(f"🎛️ Using mic: {dev['name']}")
    print(f"🎛️ Device SR: {sr}")

    n = int(sr * DURATION)
    audio = sd.rec(n, samplerate=sr, channels=1, dtype="float32", blocking=True, device=device)
    audio = np.squeeze(audio)
    return audio, sr

def resample_to_target(x, sr):
    if sr == TARGET_SR:
        return x.astype(np.float32)

    if resample_poly is None:
        raise RuntimeError("Need scipy for resampling: pip install scipy")

    print(f"🔁 Resampling {sr} Hz → {TARGET_SR} Hz")
    return resample_poly(x, TARGET_SR, sr).astype(np.float32)

def make_spectrogram_mode_c(wave_48k):
    """MODE C: raw STFT magnitude only (matches your trained model)."""
    wave_48k = pad_or_trim(wave_48k, TARGET_LEN)
    wf = tf.convert_to_tensor(wave_48k, dtype=tf.float32)

    spec = tf.signal.stft(wf, frame_length=FRAME_LENGTH, frame_step=FRAME_STEP)
    spec = tf.abs(spec)               # (374,129) raw magnitude
    spec = spec[..., tf.newaxis]      # (374,129,1)
    return spec

def send_to_esp32(cmd: str):
    url = f"{ESP32_IP}{ESP32_PATH}"
    try:
        r = requests.get(url, params={"cmd": cmd}, timeout=REQUEST_TIMEOUT_SEC)
        return True, r.text
    except Exception as e:
        return False, str(e)

def main():
    print("📦 Building model...")
    model = build_command_model()

    print("📥 Loading weights...")
    model.load_weights(CMD_WEIGHTS)
    print("✅ Model ready.\n")

    # Choose mic device (optional)
    list_input_devices()
    device = None
    choice = input("Use a specific mic device index? (press ENTER for default): ").strip()
    if choice != "":
        try:
            device = int(choice)
        except ValueError:
            print("Invalid input, using default device.")
            device = None

    print("\n🔗 ESP32 target:", f"{ESP32_IP}{ESP32_PATH}")
    print("Press ENTER to record 1 second and send command (Ctrl+C to quit).")

    last_sent_time = 0.0

    while True:
        input("\n▶ ENTER to record...")

        audio, sr = record_1s(device=device)

        absmax = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(audio**2) + 1e-12))
        print(f"🎧 Raw stats: absmax={absmax:.4f}  rms={rms:.4f}  mean={float(np.mean(audio)):.4f}")

        if rms < RMS_SILENCE_THRESHOLD:
            print(f"🟡 Too quiet (RMS<{RMS_SILENCE_THRESHOLD}). Not sending.")
            continue

        now = time.time()
        if now - last_sent_time < COOLDOWN_SEC:
            print(f"🟡 Cooldown active ({COOLDOWN_SEC}s). Not sending.")
            continue

        wave_48k = resample_to_target(audio, sr)

        spec = make_spectrogram_mode_c(wave_48k)
        X = spec[tf.newaxis, ...]

        logits = model.predict(X, verbose=0)[0]
        probs = softmax_np(logits)

        best = int(np.argmax(probs))
        pred_label = LABELS[best]
        pred_prob = float(probs[best])

        simple = MODEL_TO_SIMPLE.get(pred_label, None)
        esp_cmd = MODEL_TO_ESP32_CMD.get(pred_label, None)

        print("\n🤖 Model label:", pred_label, "| prob:", round(pred_prob, 3))
        if simple:
            print("➡️ Simple command:", simple)

        if esp_cmd is None:
            print("🟡 Not a movement command. Not sending.")
            continue

        ok, resp = send_to_esp32(esp_cmd)
        if ok:
            print(f"✅ Sent to ESP32: {esp_cmd} | Response: {resp}")
            last_sent_time = time.time()
        else:
            print(f"❌ Failed to reach ESP32: {resp}")

if __name__ == "__main__":
    main()
