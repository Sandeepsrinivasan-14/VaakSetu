"""Compare pronunciation checkpoints field by field.

  python scripts/eval_pronunciation.py DIR [DIR...]

hotel    the 42 drafted spoken targets of the hotel paragraph
fleet    the sentence's fields and 40 held-out variants
unseen   number/code/email fields of the random-value hotel sentences (data/hotel_stt/values2.jsonl); a field counts
         as right if it appears in that sentence's spoken form (Tamil or English digit names, either is a valid reading)
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaaksetu.config import ROOT, setup_console  # noqa: E402

setup_console()


def main() -> None:
    from vaaksetu.data.fleet_variants import make_variants, mandatory_item
    from vaaksetu.numwords import code_to_words
    from vaaksetu.tts.pronunciation import FIELD, PronunciationModel

    from vaaksetu.numwords import ta_cardinal

    def squash(s: str) -> str:
        """Ignore spacing and variants a listener would accept."""
        for year in range(2024, 2032):      # a year inside a code may be read whole or digit by digit
            s = s.replace(ta_cardinal(year), " ".join(tamil[d] for d in str(year)))
        for a, b in (("பீ", "பி"), ("ஹெச்", "எச்"), ("காசு", "பைசா"), ("ஐந்நூற்", "ஐநூற்"), ("நிமிடத்திற்கு", "நிமிடம்"),
                     ("மணிக்கு", "மணி"), ("பத்து இரண்டு", "பத்திரண்டு")):
            s = s.replace(a, b)
        return to_tamil(re.sub(r"[\s,]+", " ", s)).replace(" ", "")

    english = {d: code_to_words(d, "ta") for d in "0123456789"}
    tamil = dict(zip("0123456789", "பூஜ்ஜியம் ஒன்று இரண்டு மூன்று நான்கு ஐந்து ஆறு ஏழு எட்டு ஒன்பது".split()))
    by_english = {v: tamil[k] for k, v in english.items()}
    to_tamil = lambda s: " ".join(by_english.get(w, w) for w in s.split(" "))   # whole words only

    hotel = [json.loads(l) for l in open(ROOT / "data/hotel_pronunciation_corrections.jsonl", encoding="utf-8")]
    fleet = lambda items: [(v, item["elements_spoken"][k]) for item in items for k, v in item["elements"].items()]
    fresh = [json.loads(l) for l in open(ROOT / "data/hotel_stt/values2.jsonl", encoding="utf-8")]
    for folder in sys.argv[1:]:
        model = PronunciationModel.load(Path(folder), device="cuda")
        report = {}
        for name, pairs in (("hotel", [(r["written"], r["spoken"]) for r in hotel]),
                            ("fleet_mandatory", fleet([mandatory_item()])),
                            ("fleet_heldout", fleet(make_variants(40, "heldout")))):
            wrong = [(w, s, model.pronounce_field(w)) for w, s in pairs
                     if squash(model.pronounce_field(w)) != squash(s)]
            report[name] = (len(pairs) - len(wrong), len(pairs), wrong)
        fields = [(m.group(), r["spoken"]) for r in fresh for m in FIELD.finditer(r["text"])
                  if any(c.isdigit() for c in m.group())]
        wrong = []
        for written, spoken in fields:
            said = model.pronounce_field(written)
            if squash(said) not in squash(spoken):
                wrong.append((written, spoken, said))
        report["unseen"] = (len(fields) - len(wrong), len(fields), wrong)
        print(f"== {folder}")
        for name, (right, total, wrong) in report.items():
            print(f"  {name:16} {right}/{total}")
            for w, s, got in wrong[:int(8 if name != 'unseen' else 10)]:
                print(f"      {w} -> {got}")


if __name__ == "__main__":
    main()
