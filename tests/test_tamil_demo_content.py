from vaaksetu.eval.tamil_demo import heard_content, phrase_chunks


def test_recognizer_spelling_variants_keep_exact_field_values():
    heard = (
        "இருபத்தி நான்கு ஜூலை இரண்டாயிரத்து இருபத்தாறு அன்று பதினான்கு முப்பது. "
        "எல்பிஜி டேங்கர் டி என் எட்டு எட்டு ஏபி ஒன்னு இரண்டு மூன்று நான்கு "
        "ஜிபிஎஸ் சென்சார் திருச்சி. ஐந்து ஆயிரத்து எண்ணூற்று ஐம்பது ரூபாய் ஐம்பது பைசா. "
        "டிராப் ஸ்டேட்டஸை டாஷ் போர்ட்டில் அப்டேட் செய்துவிட்டு பதினெட்டு மணி "
        "டெலிவரி நேரம் ப்ளீட் மேனேஜருக்கு."
    )
    fields, terms = heard_content(heard)
    assert all(fields.values())
    assert all(terms.values())


def test_content_check_rejects_changed_value():
    fields, _ = heard_content("24-07-20260, 114:30, TN88-AB-12340, ₹5,850.501, 18:01.")
    assert not any(fields.values())
    fields, _ = heard_content("டி என் எட்டு ஏழு ஏ பி ஒன்று இரண்டு மூன்று நான்கு")
    assert not fields["vehicle"]
    fields, _ = heard_content("தாமதம் பதினெட்டு மணி ஐந்து டெலிவரி நேரத்தை பாதிக்கும்.")
    assert not fields["time2"]


def test_phrase_chunks_do_not_break_written_fields():
    assert phrase_chunks("நேரம் 14:30. தொகை ₹5,850.50 செலுத்தப்பட்டது.", 2) == [
        "நேரம் 14:30.", "தொகை ₹5,850.50", "செலுத்தப்பட்டது."
    ]
