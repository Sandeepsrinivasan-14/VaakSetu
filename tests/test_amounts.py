import pytest

from vaaksetu.config import ROOT
from vaaksetu.numwords import cardinal
from vaaksetu.tts.pronunciation import PronunciationModel

UNITS = {"en": ("rupees", "paise"), "hi": ("रुपये", "पैसे")}


@pytest.mark.parametrize("lang", ["en", "hi"])
def test_amount_checkpoint_reads_unseen_amounts(lang):
    folder = ROOT / "models" / "tts" / lang / "amounts-v001"
    if not (folder / "pronunciation.safetensors").is_file():
        pytest.skip("amount checkpoint weights are not in this checkout")
    model = PronunciationModel.load(folder)
    rupees, paise = UNITS[lang]
    for amount in (1, 99, 750, 1000, 1200, 3000, 4250, 8400, 99999):
        parts = [] if amount < 1000 else [cardinal(amount // 1000 * 1000, lang)]
        if amount % 1000 or amount < 1000:
            parts.append(cardinal(amount % 1000, lang))
        assert model.read_amounts(f"₹{amount:,}") == " ".join(parts + [rupees])
    assert model.read_amounts("x ₹1,250.50 y").endswith(f"{rupees} {cardinal(50, lang)} {paise} y")
    assert model.read_amounts("Room 12, ₹2,00,000") == "Room 12, ₹2,00,000"
