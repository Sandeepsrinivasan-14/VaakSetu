"""Continued learning for the Tamil route (`stt-ta`): corrections -> next adapter -> gate -> promote.

Without this, Tamil corrections saved in the app would only train the shared turbo model, which no longer
answers for Tamil while the route is on.

Training data  every active Tamil correction and anchor in the store, plus the route's own supporting clips when
               present (data/hotel_stt/vary.jsonl, data/real_fleurs_train).  Corrections typed in the app repeat
               HUMAN_REPEAT times so a handful of them is not drowned by the supporting clips.
Gate           the project's paired-bootstrap gate against the live route version: Tamil evaluation sets, real
               Tamil speech, and the hotel test clips when present.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from ..audio import load_audio
from ..config import ROOT, load_config
from ..data.store import DataStore
from ..registry import Registry, model_dir
from .engine import STTEngine

KEY = "stt-ta"
HUMAN_REPEAT = 8


class _Merged:
    """A route version with its adapter folded in, in the shape the evaluation helpers expect."""

    def __init__(self, version: str):
        from peft import PeftModel

        folder = model_dir(KEY, version)
        meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        base = meta["local_base"] if meta.get("local_base") and Path(meta["local_base"]).is_dir() else meta["base_model"]
        self.engine = STTEngine(base_model=base)
        self.engine.model = PeftModel.from_pretrained(self.engine.model, str(folder / "adapter")).merge_and_unload()
        self.engine.model.to(self.engine.device).eval()

    def use(self, version: str) -> None:       # the weights are fixed at construction
        pass

    def transcribe(self, audios, lang: str, batch_size: int = 4):
        return self.engine.transcribe(audios, lang, min(batch_size, 4))


def training_rows(store: DataStore) -> tuple[list[dict], list[dict]]:
    row = lambda r: {"audio_path": str(store.audio_path(r["audio_sha"])), "text": r["text"], "lang": "ta",
                     "batch": r.get("batch")}
    corrections = []
    for r in store.samples("stt", lang="ta", role="correction"):
        corrections += [row(r)] * (HUMAN_REPEAT if r.get("source") == "human-ui" else 1)
    vary = ROOT / "data" / "hotel_stt" / "vary.jsonl"
    if vary.exists():
        for line in vary.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            corrections.append({"audio_path": str(ROOT / "data" / "hotel_stt" / r["audio"]), "text": r["text"],
                                "lang": "ta", "batch": "hotel-vary"})
    real = ROOT / "data" / "real_fleurs_train" / "manifest.jsonl"
    if real.exists():
        rows = [json.loads(l) for l in real.read_text(encoding="utf-8").splitlines()]
        for r in [r for r in rows if r["lang"] == "ta"][96:]:     # the first 96 are already in the store
            corrections.append({"audio_path": str(ROOT / r["audio"]), "text": r["raw"] or r["text"], "lang": "ta",
                                "batch": "real-tamil-train-2"})
    anchors = [row(r) for r in store.samples("stt", lang="ta", role="anchor")]
    return corrections, anchors


def _eval_clips() -> tuple[list[dict], list[dict]]:
    """(synthetic sets + hotel test clips, real speech), all Tamil."""
    from ..data.seed_catalog import EVAL_SETS
    from ..eval.evaluate import load_manifest, real_speech_clips

    clips = [c for c in load_manifest() if c["set"] in EVAL_SETS and c["lang"] == "ta"]
    demo = ROOT / "data" / "hotel_tamil_demo.json"
    folder = ROOT / "data" / "hotel_stt" / "test"
    if demo.exists() and folder.exists():
        texts = [s["text"] for s in json.loads(demo.read_text(encoding="utf-8"))["segments"]]
        for path in sorted(folder.glob("*.wav")):
            number, voice = path.stem.split("_", 1)
            clips.append({"item_id": f"hotel-{path.stem}", "voice_idx": voice, "set": "hotel_test", "lang": "ta",
                          "category": "hotel", "term": None, "text": texts[int(number) - 1], "audio": path})
    return clips, [c for c in real_speech_clips() if c["lang"] == "ta"]


def cycle_stt_ta(store: DataStore, reg: Registry | None = None, promote: bool = True, epochs: int = 1,
                 log=print) -> dict:
    """Train the next route version from the live one, evaluate both, promote only if the gate passes."""
    from ..data.seed_catalog import EVAL_SETS
    from ..eval.evaluate import eval_real, eval_stt
    from ..learning import free_gpu, gate
    from .train import train_stt

    reg = reg or Registry()
    parent = reg.active(KEY)
    if parent == "base":
        raise RuntimeError("the Tamil route is off; turn it on with: python scripts/train.py rollback stt-ta v001")
    parent_meta = reg.versions(KEY)[parent]
    version = reg.next_version(KEY)
    out = model_dir(KEY, version)

    cfg = copy.deepcopy(load_config("stt"))
    cfg["base_model"] = (parent_meta["local_base"] if parent_meta.get("local_base") and Path(parent_meta["local_base"]).is_dir()
                         else parent_meta["base_model"])
    cfg["train"].update(batch_size=2, grad_accum=4, epochs=epochs, balance_batches=False)   # fits 4 GB
    corrections, anchors = training_rows(store)
    log(f"[stt-ta] training {version} (parent={parent}) on {len(corrections)} rows + {len(anchors)} anchors")
    free_gpu()
    stats = train_stt(corrections, anchors, out, parent_adapter=model_dir(KEY, parent) / "adapter", cfg=cfg, log=log)
    meta = {**stats, "parent": parent, "base_model": parent_meta["base_model"],
            "local_base": parent_meta.get("local_base", ""), "languages": ["ta"]}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    reg.register(KEY, version, meta)

    clips, real = _eval_clips()
    rows = {}
    for v in (parent, version):
        free_gpu()
        engine = _Merged(v)
        rows[v] = eval_stt(engine, v, clips, batch_size=4, log=log) + eval_real(engine, v, real, batch_size=4, log=log)
        del engine
    free_gpu()
    sets = [s for s in EVAL_SETS if s != "general"] + (["hotel_test"] if any(c["set"] == "hotel_test" for c in clips)
                                                       else [])
    ok, reasons = gate(rows[version], rows[parent], "wer", cfg["gate"]["max_general_wer_increase"],
                       cfg["gate"]["max_prev_corrections_wer_increase"], sets,
                       n_boot=cfg["gate"].get("bootstrap_samples", 300),
                       extra_sets={"real_ta": cfg["gate"]["max_real_wer_increase"]})
    promoted = ok and promote
    if promoted:
        reg.promote(KEY, version)
    reg.update(KEY, version, promoted=promoted, gate=reasons, gate_passed=ok)
    for reason in reasons:
        log("  " + reason)
    log(f"{KEY} {version}: " + ("PROMOTED to active" if promoted else
                               "passed the gate, not promoted (asked not to)" if ok else
                               "kept as candidate (not promoted)"))
    return {"key": KEY, "version": version, "parent": parent, "promoted": promoted, "gate": reasons}
