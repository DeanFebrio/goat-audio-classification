"""Audio preprocessing and features, identical to section 6 of the revised notebook."""
import librosa
import numpy as np

SR = 22050
CLIP_SECONDS = 2.0
N_SAMPLES = int(SR * CLIP_SECONDS)
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
N_MFCC = 40
N_FRAMES = 1 + N_SAMPLES // HOP_LENGTH  # 87

PREPROCESS = {"sr": SR, "clip_seconds": CLIP_SECONDS, "n_fft": N_FFT, "hop_length": HOP_LENGTH,
              "n_mels": N_MELS, "n_mfcc": N_MFCC, "trim_silence": False, "trim_top_db": 60,
              "peak_normalize": False}


def load_audio(path):
    """Load as mono at 22.05 kHz, before padding/cutting."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    if len(y) == 0:
        raise ValueError("the file contains no audio samples")
    return y


def fix_clip(y):
    """Zero-pad at the end, or cut, to exactly 2 s."""
    return librosa.util.fix_length(y, size=N_SAMPLES)


def mfcc_stack(y):
    """(120, 87): MFCC, delta, delta-delta."""
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS)
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)
    return np.vstack([mfcc, d1, d2]).astype(np.float32)


def log_mel(y):
    """Log-mel spectrogram with the same STFT settings the MFCCs are computed from."""
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS)
    return librosa.power_to_db(mel, ref=np.max)


def select_feature(stack, feature):
    if feature == "mfcc":
        return stack[..., :N_MFCC, :]
    if feature == "mfcc_delta":
        return stack
    raise ValueError(f"unsupported feature set: {feature}")


def to_model_input(batch, norm, input_kind):
    """batch: (N, coefficients, frames) -> array in the layout the model was trained on."""
    if norm is not None:
        mean, std = norm
        batch = ((batch - mean) / std).astype(np.float32)
    if input_kind == "cnn":
        return batch[..., np.newaxis]
    if input_kind == "seq":
        return np.transpose(batch, (0, 2, 1))
    raise ValueError(f"unsupported input kind: {input_kind}")
