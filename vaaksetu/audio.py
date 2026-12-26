"""Audio I/O and augmentation helpers (librosa/soundfile only - no torchaudio)."""
from __future__ import annotations

import hashlib
import io
import shutil
import subprocess
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt
import soundfile as sf

from .config import SAMPLE_RATE


def fit_whisper_window(wav: np.ndarray, max_s: float = 27) -> np.ndarray:
    """Fit a short passage into one Whisper window without dropping the end."""
    rate = len(wav) / (max_s * SAMPLE_RATE)
    return librosa.effects.time_stretch(wav, rate=rate) if rate > 1 else wav


def split_chunks(wav: np.ndarray, max_s: float = 28, sr: int = SAMPLE_RATE) -> list[np.ndarray]:
    """Split long audio at quiet points within Whisper's input window."""
    step, window = int(max_s * sr), int(0.2 * sr)
    chunks, start = [], 0
    while len(wav) - start > step:
        lo, hi = start + int(step * 0.7), start + step
        energy = np.convolve(wav[lo:hi] ** 2, np.ones(window) / window, mode="valid")
        cut = lo + int(np.argmin(energy)) + window // 2
        chunks.append(wav[start:cut])
        start = cut
    chunks.append(wav[start:])
    return [chunk for chunk in chunks if len(chunk) >= int(0.1 * sr)]


def load_audio(path_or_bytes, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load any audio file (wav/mp3/flac/...) as mono float32 at `sr`."""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        path_or_bytes = io.BytesIO(path_or_bytes)
    y, _ = librosa.load(path_or_bytes, sr=sr, mono=True)
    return y.astype(np.float32)


def _ffmpeg_exe() -> str | None:
    """System ffmpeg if present, otherwise the binary bundled with `imageio-ffmpeg`."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def decode_audio_file(path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode a recording/upload (wav/flac/ogg directly; webm/mp4/m4a/mp3 through ffmpeg)
    to mono float32 at `sr`.

    Browser microphone recordings arrive as WebM/Opus.  Gradio's own numpy path needs a
    system ffmpeg *and* ffprobe for that and fails without them, so the app asks Gradio for
    the raw file path and decodes it here instead (no ffprobe needed)."""
    path = str(path)
    try:
        y, file_sr = sf.read(path, dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if file_sr != sr:
            y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
        return np.ascontiguousarray(y, dtype=np.float32)
    except Exception as first:
        exe = _ffmpeg_exe()
        if exe is None:
            raise RuntimeError(f"Cannot decode '{Path(path).name}' ({first}). Install ffmpeg or run "
                               "`pip install imageio-ffmpeg` to read browser/compressed recordings.") from first
        proc = subprocess.run([exe, "-v", "error", "-nostdin", "-i", path, "-f", "f32le", "-ac", "1",
                               "-ar", str(sr), "-"], capture_output=True)
        if proc.returncode != 0 or not proc.stdout:
            raise RuntimeError(f"Cannot decode '{Path(path).name}': "
                               f"{proc.stderr.decode(errors='replace').strip()[:200] or first}") from first
        return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def to_mono_16k(y: np.ndarray, orig_sr: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1) if y.shape[1] < y.shape[0] else y.mean(axis=0)
    if np.abs(y).max(initial=0) > 1.5:  # int16 from gradio
        y = y / 32768.0
    if orig_sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=orig_sr, target_sr=SAMPLE_RATE)
    return y.astype(np.float32)


def wav_bytes(y: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.clip(y, -1, 1), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def save_wav(path: Path, y: np.ndarray, sr: int = SAMPLE_RATE) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.clip(y, -1, 1), sr, subtype="PCM_16")
    return path


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def augment(y: np.ndarray, rng: np.random.Generator, strong: bool = False) -> np.ndarray:
    """Light augmentation so a handful of corrections generalise:
    speed perturbation, random gain and additive noise.
    `strong` (train.augment: strong) also adds a random room, a telephone band and noise down to 3 dB."""
    if strong:
        if rng.random() < 0.3:      # synthetic room, direct sound plus a decaying noise tail
            n = int(rng.uniform(0.2, 0.6) * SAMPLE_RATE)
            rir = rng.normal(0, 1, n) * np.exp(-np.arange(n) / (n / 5))
            rir *= rng.uniform(1, 4) / np.abs(rir).sum()
            rir[0] = 1.0
            peak = np.abs(y).max()
            y = fftconvolve(y, rir)[: len(y)]
            y = (y * peak / (np.abs(y).max() + 1e-9)).astype(np.float32)
        if rng.random() < 0.25:     # telephone band
            y = sosfilt(butter(4, [300, 3400], btype="band", fs=SAMPLE_RATE, output="sos"), y).astype(np.float32)
        if rng.random() < 0.3:
            p = float(np.mean(y ** 2)) + 1e-9
            y = y + rng.normal(0, np.sqrt(p / 10 ** (rng.uniform(3, 15) / 10)), size=y.shape).astype(np.float32)
    if rng.random() < 0.7:
        rate = float(rng.uniform(0.9, 1.1))
        y = librosa.effects.time_stretch(y, rate=rate)
    y = y * float(rng.uniform(0.6, 1.2))
    if rng.random() < 0.7:
        snr_db = float(rng.uniform(15, 30))
        p = float(np.mean(y ** 2)) + 1e-9
        y = y + rng.normal(0, np.sqrt(p / 10 ** (snr_db / 10)), size=y.shape).astype(np.float32)
    return np.clip(y, -1, 1).astype(np.float32)
