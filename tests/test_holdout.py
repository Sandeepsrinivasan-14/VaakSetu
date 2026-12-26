import csv

import numpy as np
import pytest

from vaaksetu.audio import save_wav
from vaaksetu.eval.holdout import COLUMNS, evaluate, load_holdout, require_adapter_weights
from vaaksetu.registry import Registry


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

def test_holdout_requires_weights_for_the_active_adapter(tmp_path, monkeypatch):
    registry = Registry(tmp_path / "registry.json")
    registry.register("stt", "v001", {})
    registry.promote("stt", "v001")
    monkeypatch.setattr("vaaksetu.registry.MODELS_DIR", tmp_path)
    adapter = tmp_path / "stt" / "v001" / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}")

    require_adapter_weights(["base"], registry)
    with pytest.raises(ValueError, match=r"v001.*trained adapter weights"):
        require_adapter_weights(["active"], registry)

    (adapter / "adapter_model.safetensors").touch()
    require_adapter_weights(["base", "active"], registry)
