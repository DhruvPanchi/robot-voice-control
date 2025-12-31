import time
import numpy as np
import sounddevice as sd
import tensorflow as tf

try:
    from scipy.signal import resample_poly  # pip install scipy
except ImportError:
    resample_poly = None

import requests  # pip install requests

# -----------------------
# Imports (models.py or model_defs.py)
# -----------------------
try:
    from model_defs import build_command_model, build_binary_model
except Exception:
    from models import build_command_model, build_binary_model


# =======================
# ESP32 Settings
# =======================
ESP32_IP = "http://192.168.86.26"   # <<< CHANGE to your ESP32 IP
ESP32_PATH = "/command"
REQUEST_TIMEOUT_SEC = 2.0

# =======================
# Weights
# =======================
CMD_WEIGHTS = "speech_command.weights.h5"
BIN_WEIGHTS = "binary_audio_command.weights.h5"

# =======================
# Labels / command mapping
# =======================
LABELS = [
    "Background Noise",
    "Dhruv_down",
    "Dhruv_go",
    "Dhruv_left",
    "Dhruv_right",
]

MODEL_TO_ESP32_CMD = {
    "Dhruv_go": "Dhruv_go",
    "Dhruv_down": "Dhruv_down",
    "Dhruv_left": "Dhruv_left",
    "Dhruv_right": "Dhruv_right",
}

MODEL_TO_SIMPLE = {
    "Dhruv_go": "go",
    "Dhruv_down": "down",
    "Dhruv_left": "left",
    "Dhruv_right": "right",
}

# =======================
# Audio / preprocessing
# =======================
TARGET_SR = 48000
DURATION = 1.0

FRAME_LENGTH = 255
FRAME_STEP = 128

CMD_LEN = TARGET_SR       # 1 second
BIN_LEN = 15999           # ~0.333 sec (124 frames)

# =======================
# Thresholds / gates
# =======================
RMS_SILENCE_THRESHOLD = 0.01
SPEAKER_THRESHOLD = 0.8       # binary "is Dhruv?"
COMMAND_THRESHOLD = 0.8        # 🔒 NEW: command confidence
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

def make_spec_mode_c(wave_48k, target_len):
    wave_48k = pad_or_trim(wave_48k, target_len)
    wf = tf.convert_to_tensor(wave_48k, dtype=tf.float32)
    spec = tf.signal.stft(wf, frame_length=FRAME_LENGTH, frame_step=FRAME_STEP)
    spec = tf.abs(spec)
    spec = spec[..., tf.newaxis]
    return spec

def speaker_score_from_1s(binary_model, wave_48k_1s):
    wave_48k_1s = pad_or_trim(wave_48k_1s, CMD_LEN)
    starts = [0, (CMD_LEN - BIN_LEN) // 2, CMD_LEN - BIN_LEN]
    scores = []

    for s in starts:
        chunk = wave_48k_1s[s:s + BIN_LEN]
        spec = make_spec_mode_c(chunk, BIN_LEN)
        X = spec[tf.newaxis, ...]
        score = float(binary_model.predict(X, verbose=0)[0][0])
        scores.append(score)

    return max(scores), scores

def predict_command(command_model, wave_48k_1s):
    wave_48k_1s = pad_or_trim(wave_48k_1s, CMD_LEN)
    spec = make_spec_mode_c(wave_48k_1s, CMD_LEN)
    X = spec[tf.newaxis, ...]
    logits = command_model.predict(X, verbose=0)[0]
    probs = softmax_np(logits)
    best = int(np.argmax(probs))
    return best, float(probs[best]), probs

def send_to_esp32(cmd: str):
    url = f"{ESP32_IP}{ESP32_PATH}"
    try:
        r = requests.get(url, params={"cmd": cmd}, timeout=REQUEST_TIMEOUT_SEC)
        return True, r.text
    except Exception as e:
        return False, str(e)

def main():
    print("📦 Building models...")
    command_model = build_command_model()
    binary_model = build_binary_model()

    print("📥 Loading weights...")
    command_model.load_weights(CMD_WEIGHTS)
    binary_model.load_weights(BIN_WEIGHTS)
    print("✅ Models ready.\n")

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
    print("Press ENTER to record 1 second. Ctrl+C to quit.")

    last_sent_time = 0.0

    while True:
        input("\n▶ ENTER to record...")

        audio, sr = record_1s(device=device)
        rms = float(np.sqrt(np.mean(audio**2) + 1e-12))
        print(f"🎧 RMS={rms:.4f}")

        if rms < RMS_SILENCE_THRESHOLD:
            print("🟡 Silence gate hit. Ignoring.")
            continue

        now = time.time()
        if now - last_sent_time < COOLDOWN_SEC:
            print("🟡 Cooldown active. Ignoring.")
            continue

        wave_48k = resample_to_target(audio, sr)

        # 1️⃣ Speaker gate
        speaker_max, speaker_scores = speaker_score_from_1s(binary_model, wave_48k)
        print(f"🧑 Speaker scores: {[round(s,3) for s in speaker_scores]} | max={speaker_max:.3f}")

        if speaker_max < SPEAKER_THRESHOLD:
            print("⛔ Speaker gate failed. Ignoring.")
            continue

        # 2️⃣ Command prediction
        best_i, best_p, probs = predict_command(command_model, wave_48k)
        pred_label = LABELS[best_i]

        print(f"🤖 Command candidate: {pred_label} | prob={best_p:.3f}")

        if best_p < COMMAND_THRESHOLD:
            print(f"⛔ Command confidence below threshold ({COMMAND_THRESHOLD}). Ignoring.")
            continue

        # 3️⃣ Send to ESP32
        esp_cmd = MODEL_TO_ESP32_CMD.get(pred_label)
        if esp_cmd is None:
            print("🟡 Not a movement command. Ignoring.")
            continue

        ok, resp = send_to_esp32(esp_cmd)
        if ok:
            print(f"✅ Sent to ESP32: {esp_cmd} | Response: {resp}")
            last_sent_time = time.time()
        else:
            print(f"❌ ESP32 error: {resp}")

if __name__ == "__main__":
    main()
