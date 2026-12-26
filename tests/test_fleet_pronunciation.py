"""Regression checks for written-field boundaries in the Tamil demo."""

from vaaksetu.tts.pronunciation import PronunciationModel


def test_pronunciation_keeps_sentence_punctuation_outside_field(monkeypatch):
    model = PronunciationModel("01", "a", width=8)
    monkeypatch.setattr(model, "pronounce", lambda value: f"[{value}]")

    assert model.normalize("24-07-2026 அன்று ₹5,850.50. TN88-AB-1234, 18:00.") == (
        "[24-07-2026] அன்று [₹5,850.50]. [TN88-AB-1234], [18:00]."
    )


def test_component_model_uses_learned_predictions_for_each_field_part(monkeypatch):
    model = PronunciationModel("@^01", "a", width=8)
    monkeypatch.setattr(model, "pronounce", lambda value: f"[{value}]")

    assert model.pronounce_field("24-07-2026") == "[^024] [^107] [^22026]"
    assert model.pronounce_field("TN88-AB-12") == "[@T] [@N] [@8] [@8] [@A] [@B] [@1] [@2]"


def test_unseen_values_are_read_piece_by_piece(monkeypatch):
    """Codes, amounts, phone numbers and emails must not be recalled as one memorised string."""
    model = PronunciationModel("~01", "a", width=8)
    monkeypatch.setattr(model, "pronounce", lambda value: f"[{value}]")

    assert model.pronounce_field("CN@15") == "[~aC] [~aN] [~@] [~d1] [~d5]"
    assert model.pronounce_field("₹39,500.05") == "[~K39] [~L500] [~R] [~L5] [~P]"
    assert model.pronounce_field("₹2,000") == "[~k2] [~R]"
    assert model.pronounce_field("+91") == "[~+] [~d9] [~d1]"
    assert model.pronounce_field("85709") == "[~d8] [~d5] [~d7] [~d0] [~d9]"
    assert model.pronounce_field("18%") == "[~L18] [~%]"
    assert model.pronounce_field("6:05") == "[~L6] [~h] [~L5] [~m]"
    assert model.pronounce_field("14:30") == "[~L14] [~L30]"
    assert model.pronounce_field("ab2@gmail.com") == "[ab] [~d2] [~@] [gmail] [~.] [com]"
