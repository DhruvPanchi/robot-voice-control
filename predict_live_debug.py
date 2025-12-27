import numpy as np
import sounddevice as sd
import tensorflow as tf

try:
    from scipy.signal import resample_poly  # pip install scipy
except ImportError:
    resample_poly = None

from models import build_command_model  # adjust if needed

CMD_WEIGHTS = "speech_command.weights.h5"

LABELS = [
    "Background Noise",
    "Dhruv_down",
    "Dhruv_go",
    "Dhruv_left",
    "Dhruv_right",
]

TARGET_SR = 48000
DURATION = 1.0
TARGET_LEN = int(TARGET_SR * DURATION)

FRAME_LENGTH = 255
FRAME_STEP = 128

RMS_SILENCE_THRESHOLD = 0.01

def softmax_np(x):
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / np.sum(ex)

def pad_or_trim(x, n):
    if len(x) < n:
        return np.pad(x, (0, n - len(x)))
    return x[:n]

def record_1s():
    dev = sd.query_devices(None, "input")
    sr = int(dev["default_samplerate"])
    print(f"🎛️ Using mic: {dev['name']}")
    print(f"🎛️ Device SR: {sr}")

    n = int(sr * DURATION)
    audio = sd.rec(n, samplerate=sr, channels=1, dtype="float32", blocking=True)
    audio = np.squeeze(audio)
    return audio, sr

def resample_to_target(x, sr):
    if sr == TARGET_SR:
        return x.astype(np.float32)
    if resample_poly is None:
        raise RuntimeError("Need scipy for resampling: pip install scipy")
    print(f"🔁 Resampling {sr} Hz → {TARGET_SR} Hz")
    return resample_poly(x, TARGET_SR, sr).astype(np.float32)

def stft_mag(wave_48k):
    wave_48k = pad_or_trim(wave_48k, TARGET_LEN)
    wf = tf.convert_to_tensor(wave_48k, dtype=tf.float32)
    spec = tf.signal.stft(wf, frame_length=FRAME_LENGTH, frame_step=FRAME_STEP)
    spec = tf.abs(spec)  # (374,129)
    return spec

def make_spec_variant(wave_48k, mode: str):
    """
    mode A: mag -> log -> /max  (your current)
    mode B: mag -> /max         (no log)
    mode C: mag                (raw magnitude, no log, no /max)
    """
    spec = stft_mag(wave_48k)

    if mode == "A":
        spec = tf.math.log(spec + 1e-10)
        spec = tf.math.divide_no_nan(spec, tf.reduce_max(spec))
    elif mode == "B":
        spec = tf.math.divide_no_nan(spec, tf.reduce_max(spec))
    elif mode == "C":
        pass
    else:
        raise ValueError("Unknown mode")

    spec = spec[..., tf.newaxis]  # (374,129,1)
    return spec

def print_norm_layer_stats(model):
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Normalization):
            m = layer.mean.numpy().reshape(-1)
            v = layer.variance.numpy().reshape(-1)
            print("🧪 Normalization layer found.")
            print("   mean sample:", m[:5])
            print("   var  sample:", v[:5])
            print("   mean abs avg:", float(np.mean(np.abs(m))))
            print("   var  avg    :", float(np.mean(v)))
            return
    print("ℹ️ No Normalization layer in model.")

def run_one(model, wave_48k, mode):
    spec = make_spec_variant(wave_48k, mode)
    X = spec[tf.newaxis, ...]
    logits = model.predict(X, verbose=0)[0]
    probs = softmax_np(logits)

    best = int(np.argmax(probs))
    return logits, probs, best

def main():
    print("📦 Building model...")
    model = build_command_model()

    print("📥 Loading weights...")
    model.load_weights(CMD_WEIGHTS)
    print("✅ Loaded weights\n")

    print_norm_layer_stats(model)

    input("\nPress ENTER to record 1s...")
    audio, sr = record_1s()

    absmax = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio**2) + 1e-12))
    print(f"🎧 Raw stats: absmax={absmax:.4f}  rms={rms:.4f}")

    if rms < RMS_SILENCE_THRESHOLD:
        print("⚠️ Too quiet (RMS gate). Speak louder / closer.")
        return

    wave_48k = resample_to_target(audio, sr)

    # Print spectrogram sanity stats (raw mag)
    raw_mag = stft_mag(wave_48k).numpy()
    print("\n📈 STFT mag stats:",
          "min=", float(raw_mag.min()),
          "max=", float(raw_mag.max()),
          "mean=", float(raw_mag.mean()))

    print("\n=== Trying preprocessing variants ===")
    for mode in ["A", "B", "C"]:
        logits, probs, best = run_one(model, wave_48k, mode)
        print(f"\nMode {mode}:")
        print("  best:", LABELS[best], "| prob:", round(float(probs[best]), 4))
        print("  logits:", [round(float(x), 3) for x in logits])
        print("  probs :", [round(float(x), 4) for x in probs])

if __name__ == "__main__":
    main()
