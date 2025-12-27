import numpy as np
import tensorflow as tf
import soundfile as sf
from scipy.signal import resample_poly

from models import build_command_model  # adjust if needed

CMD_WEIGHTS = "speech_command.weights.h5"

LABELS = [
    "Background Noise",
    "Dhruv_down",
    "Dhruv_go",
    "Dhruv_left",
    "Dhruv_right",
]

MODEL_TO_SIMPLE = {
    "Dhruv_go": "go",
    "Dhruv_down": "down",
    "Dhruv_left": "left",
    "Dhruv_right": "right",
}

TARGET_SR = 48000
DURATION = 1.0
WIN_LEN = int(TARGET_SR * DURATION)

FRAME_LENGTH = 255
FRAME_STEP = 128

def softmax_np(x):
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / np.sum(ex)

def pad_or_trim(x, n):
    if len(x) < n:
        return np.pad(x, (0, n - len(x)))
    return x[:n]

def resample_to_target(x, sr):
    if sr == TARGET_SR:
        return x.astype(np.float32)
    print(f"🔁 Resampling {sr} Hz → {TARGET_SR} Hz")
    return resample_poly(x, TARGET_SR, sr).astype(np.float32)

def make_spec(wave_48k):
    wave_48k = pad_or_trim(wave_48k, WIN_LEN)
    wf = tf.convert_to_tensor(wave_48k, dtype=tf.float32)

    spec = tf.signal.stft(wf, frame_length=FRAME_LENGTH, frame_step=FRAME_STEP)
    spec = tf.abs(spec)
    spec = tf.math.log(spec + 1e-10)
    spec = tf.math.divide_no_nan(spec, tf.reduce_max(spec))
    spec = spec[..., tf.newaxis]  # (374,129,1)
    return spec

def main(path="test.wav"):
    print("📦 Building model...")
    model = build_command_model()
    model.load_weights(CMD_WEIGHTS)
    print("✅ Loaded weights\n")

    audio, sr = sf.read(path)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    print(f"🎧 Loaded {path} | sr={sr} | samples={len(audio)}")

    audio = resample_to_target(audio, sr)

    spec = make_spec(audio)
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

    print("\nAll probs:")
    for i, name in enumerate(LABELS):
        print(f"  {name:20s}: {float(probs[i]):.4f}")

if __name__ == "__main__":
    main("test.wav")
