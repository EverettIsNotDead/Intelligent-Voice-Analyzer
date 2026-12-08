from iva.result_format import format_gender_prediction, format_speaker_prediction


def test_gender_formats_male_and_female_labels():
    assert format_gender_prediction("male", 0.95).title == "Erkek"
    assert format_gender_prediction("female", 0.95).title == "Kadın"


def test_gender_below_threshold_is_not_determined():
    result = format_gender_prediction("male", 0.79)

    assert result.title == "Belirlenemedi"
    assert result.detail == "En yakın sonuç %79.0 - Erkek"


def test_gender_at_threshold_is_determined():
    result = format_gender_prediction("female", 0.80)

    assert result.title == "Kadın"


def test_speaker_below_threshold_is_not_determined():
    result = format_speaker_prediction("Abdulkadir", 0.64)

    assert result.title == "Belirlenemedi"
    assert result.detail == "En yakın sonuç %64.0 - Abdulkadir"


def test_speaker_at_threshold_is_determined():
    result = format_speaker_prediction("Ceren", 0.65)

    assert result.title == "Ceren"
