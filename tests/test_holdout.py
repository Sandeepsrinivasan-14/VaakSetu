import csv

import numpy as np
import pytest

from vaaksetu.audio import save_wav
from vaaksetu.eval.holdout import COLUMNS, evaluate, load_holdout


def test_holdout_scores_alternative_versions_separately(tmp_path):
    audio = tmp_path / "consented.wav"
    save_wav(audio, np.zeros(1600, dtype=np.float32))
    manifest = tmp_path / "holdout.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerow(["clip-1", audio.name, "en", "pin", "PIN 0123"])

    class Engine:
        def use(self, version):
            self.version = version
            return version

        def transcribe(self, clips, language, batch_size):
            assert len(clips) == 1 and language == "en"
            return ["PIN 0123" if self.version == "base" else "PIN 123"]

    scores = evaluate(Engine(), load_holdout(manifest), ["base", "v001"], 1)
    assert scores["base"]["languages"]["en"]["pin"]["exact_sentence"] == 1
    assert scores["v001"]["languages"]["en"]["pin"]["exact_sentence"] == 0


def test_holdout_rejects_audio_outside_manifest_folder(tmp_path):
    folder = tmp_path / "clips"
    folder.mkdir()
    (tmp_path / "outside.wav").touch()
    manifest = folder / "holdout.csv"
    manifest.write_text("id,audio,language,category,text\nclip-1,../outside.wav,en,pin,PIN 0123\n")
    with pytest.raises(ValueError, match="outside the manifest folder"):
        load_holdout(manifest)
