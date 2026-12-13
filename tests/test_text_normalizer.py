from src.text_normalizer import normalize_text


def test_apostrophes_unified():
    assert normalize_text("Ng’ato") == "ng'ato"
    assert normalize_text("ng`ato") == "ng'ato"


def test_annotations_and_punctuation_removed():
    assert normalize_text("[noise] Ber ahinya!! (laughter)") == "ber ahinya"
    assert normalize_text("<unk> wuoth, {cough} maber.") == "wuoth maber"


def test_edge_apostrophes_and_hyphens_dropped():
    assert normalize_text("  -dhako-  'nyako' ") == "dhako nyako"


def test_whitespace_and_case():
    assert normalize_text("  JAOK   Kisumu \n") == "jaok kisumu"


def test_empty():
    assert normalize_text(None) == ""
    assert normalize_text("   ") == ""
    assert normalize_text("[noise]") == ""


def test_idempotent():
    s = "Ng’ato  nyalo konyo, ber ahinya!"
    assert normalize_text(normalize_text(s)) == normalize_text(s)


def test_decode_audio_bytes_resamples():
    import io

    import numpy as np
    import soundfile as sf

    from src.data_prep import decode_audio_bytes

    buf = io.BytesIO()
    sf.write(buf, np.zeros(22050, dtype=np.float32), 22050, format="WAV")
    out = decode_audio_bytes(buf.getvalue(), "x.wav", 16000)
    assert abs(len(out) - 16000) <= 1
