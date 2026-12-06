import numpy as np
import pytest
import rapidocr
from rapidocr.utils.download_file import DownloadFileException

from geoguessr_ai.knowledge.text import TextLine
from geoguessr_ai.ocr import SignReader, _pad_width, _steep, pick_reading, script_of


@pytest.mark.parametrize("wrong", [DownloadFileException("Failed to download"), OSError("cut off")])
def test_says_so_if_it_cant_download_its_models(monkeypatch, wrong):
    def cant(**_):
        raise wrong

    monkeypatch.setattr(rapidocr, "RapidOCR", cant)

    with pytest.raises(ConnectionError, match="Couldn't download the sign reader"):
        SignReader(models=["latin"])


def test_lines_are_padded_to_a_few_widths():
    crop = np.full((20, 130, 3), 40, np.uint8)
    padded = _pad_width(crop)
    assert padded.shape == (20, 160, 3) and (padded[:, :130] == crop).all()
    assert _pad_width(padded) is padded


def test_script_of_letters():
    assert [script_of(c) for c in "aЖ가ア中α5"] == [
        "latin",
        "cyrillic",
        "hangul",
        "kana",
        "han",
        "greek",
        None,
    ]


def test_keeps_the_most_confident_reading_in_its_own_script():
    line = pick_reading([("latin", "Soul Yeok", 0.41), ("hangul", "서울역", 0.97)], 0.8)
    assert line == TextLine("서울역", "hangul", 0.97)


def test_latin_text_read_by_another_script_is_still_latin():
    line = pick_reading([("latin", "Rua Augusta", 0.93), ("hangul", "Rua Augusta", 0.95)], 0.8)
    assert line == TextLine("Rua Augusta", "latin", 0.95)


def test_kana_tells_japanese_from_chinese():
    assert pick_reading([("han", "東京駅はこちら", 0.9)], 0.8).script == "kana"
    assert pick_reading([("han", "台北車站", 0.9)], 0.8).script == "han"


def test_drops_unsure_letterless_or_mixed_up_readings():
    assert pick_reading([("latin", "Rua", 0.5)], 0.8) is None
    assert pick_reading([("hangul", "5", 0.99)], 0.8) is None
    assert pick_reading([("latin", "+44 20 7946 0958", 0.9)], 0.8).text.startswith("+44")


def test_text_running_up_or_down_the_picture_is_steep():
    across = np.float32([[0, 0], [100, 10], [100, 40], [0, 30]])
    up = np.float32([[0, 100], [10, 0], [40, 0], [30, 100]])
    assert not _steep(across) and _steep(up) and _steep(up[[1, 2, 3, 0]])


class InvalidProtobuf(RuntimeError):
    """Named as ONNX Runtime's own, raised loading a garbled model file."""


def test_loads_its_models_again_if_one_was_left_half_written(monkeypatch):
    tries = []

    def engine(**_):
        tries.append(1)
        if len(tries) == 1:
            raise InvalidProtobuf("Load model from ch_PP-OCRv5_det_mobile.onnx failed")
        raise DownloadFileException("stop here: loaded again")

    monkeypatch.setattr(rapidocr, "RapidOCR", engine)

    with pytest.raises(ConnectionError):
        SignReader(models=["latin"])
    assert len(tries) == 2


def _hold_the_models(held, done):
    from geoguessr_ai.ocr import _models_lock

    with _models_lock():
        held.set()
        done.wait(10)


def test_one_process_at_a_time_loads_the_models():
    import multiprocessing

    from geoguessr_ai.ocr import _models_lock

    held, done = multiprocessing.Event(), multiprocessing.Event()
    other = multiprocessing.Process(target=_hold_the_models, args=(held, done))
    other.start()
    try:
        assert held.wait(30)
        import threading

        got = threading.Event()

        def take():
            with _models_lock():
                got.set()

        threading.Thread(target=take, daemon=True).start()
        assert not got.wait(1.5)  # the other holds it
        done.set()
        assert got.wait(15)
    finally:
        done.set()
        other.join(15)
