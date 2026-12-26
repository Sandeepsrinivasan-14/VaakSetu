"""Public Hugging Face Space: the same interface as the local app, without corrections or training."""

import os

ON_SPACE = bool(os.environ.get("SPACE_ID"))
os.environ["VAAKSETU_PUBLIC_DEMO"] = "1"
if ON_SPACE:
    import spaces  # Import before PyTorch so ZeroGPU can initialize its CUDA runtime.

import soundfile as sf

from app.app import build as build_app, stt_engine, tts_engine
from vaaksetu.config import LANGS


def gpu_seconds(first, *_) -> int:
    """GPU time to reserve for one request. Visitors have a small daily allowance and a request is refused
    when the reservation exceeds what is left, so reserve by size: `first` is a recording or the text."""
    if first and os.path.isfile(str(first)):
        try:
            seconds = sf.info(str(first)).duration
        except RuntimeError:          # browser formats soundfile cannot read: assume about 16 kB per second
            seconds = os.path.getsize(first) / 16_000
        return int(min(60, 20 + seconds * 0.25))
    return int(min(60, 15 + len(str(first or "")) * 0.03))


def build():
    return build_app(gpu=spaces.GPU(duration=gpu_seconds) if ON_SPACE else lambda fn: fn)


if __name__ == "__main__":
    if ON_SPACE:
        stt = stt_engine()
        stt.use("active")
        version = stt._tamil_version()
        if version:                       # load the Tamil model now, not inside the first GPU request
            stt._tamil_engine(version)
            stt._activate(stt.shared)
        tts = tts_engine()
        for lang in LANGS:
            tts.get(lang, "base")
            tts.get(lang, "active")
    build().queue(max_size=12).launch(
        server_name="0.0.0.0" if ON_SPACE else "127.0.0.1", max_file_size="30mb",
        ssr_mode=False,      # server-side rendering reorders the CSS and shrinks the header title
    )
