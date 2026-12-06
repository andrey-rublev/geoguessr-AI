"""Read the writing in Street View screenshots: signs, shop fronts and Google's road labels.

Text is found in each image, then all its lines are read together by one recogniser per script,
and each line keeps its most confident reading. Uses RapidOCR (PaddleOCR's models on ONNX
Runtime), which downloads its models, about 100 MB, the first time.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .config import Region
from .knowledge.text import TextLine

RECOGNISERS = {  # RapidOCR recognition model: the script it reads, besides Latin
    "latin": "latin",
    "ch": "han",
    "korean": "hangul",
    "cyrillic": "cyrillic",
    "el": "greek",
    "th": "thai",
    "arabic": "arabic",
    "devanagari": "devanagari",
}
DETECT_WIDTH = 1024
"""Text is looked for on a copy at most this wide: several times faster, and signs still show."""
MIN_BOX_SCORE = 0.6
MIN_TEXT_HEIGHT = 10
"""Pixels; smaller text can't be read reliably anyway."""
MAX_LINES = 12
"""Only the biggest lines of text in an image are read."""
WORDS_WIDTH = 1600
"""The game's own words, like Menu and Guess, are looked for on a copy of the screen at most
this wide: about a second for a whole screen, and they still show."""
WIDTH_STEP = 4
"""Lines are padded to a width that is a multiple of this many heights (see _pad_width)."""
_RANGES = {
    "latin": ((0x41, 0x5A), (0x61, 0x7A), (0xC0, 0x24F), (0x1E00, 0x1EFF)),
    "hangul": ((0xAC00, 0xD7A3), (0x1100, 0x11FF), (0x3130, 0x318F)),
    "kana": ((0x3040, 0x30FF), (0x31F0, 0x31FF), (0xFF66, 0xFF9D)),
    "han": ((0x4E00, 0x9FFF), (0x3400, 0x4DBF)),
    "cyrillic": ((0x400, 0x4FF),),
    "greek": ((0x370, 0x3FF),),
    "thai": ((0xE00, 0xE7F),),
    "arabic": ((0x600, 0x6FF), (0x750, 0x77F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)),
    "devanagari": ((0x900, 0x97F),),
}
_NOT_A_SIGN = re.compile(
    r"google|©|image capture|report a problem|keyboard shortcuts"
    r"|player has guessed|time reduced",  # what a multiplayer round says over Street View
    re.I,
)


@dataclass(frozen=True)
class Word:
    """A line of text read in a picture, and the box round it there, in its pixels."""

    text: str
    box: Region


def script_of(char: str) -> str | None:
    """The writing system of a letter, ``"other"`` for unknown ones, ``None`` for non-letters."""
    if not char.isalpha():
        return None
    code = ord(char)
    for script, ranges in _RANGES.items():
        if any(low <= code <= high for low, high in ranges):
            return script
    return "other"


def pick_reading(readings: Iterable[tuple[str, str, float]], min_score: float) -> TextLine | None:
    """Choose one line's reading from ``(recogniser's script, text, confidence)`` candidates.

    A reading counts if it is confident and mostly in its recogniser's script, or plain Latin
    (every recogniser also reads Latin), or a long run of digits such as a phone number.
    """
    best = None
    for model_script, text, score in readings:
        text = text.strip()
        if score < min_score:
            continue
        counts = Counter(s for s in map(script_of, text) if s)
        letters = sum(counts.values())
        script, native = model_script, counts[model_script]
        if model_script == "han" and counts["kana"]:  # Japanese mixes kana with Chinese characters
            script, native = "kana", counts["kana"] + counts["han"]
        if native >= 2 and native * 2 >= letters:
            candidate = TextLine(text, script, score)
        elif counts["latin"] >= 2 and counts["latin"] >= 0.8 * letters:
            candidate = TextLine(text, "latin", score)
        elif letters == 0 and sum(c.isdigit() for c in text) >= 6:
            candidate = TextLine(text, "latin", score)
        else:
            continue
        if best is None or score > best.score:
            best = candidate
    return best


def _plainly_latin(text: str, score: float) -> bool:
    """A confident reading made almost only of Latin letters: other scripts needn't try."""
    scripts = [s for s in map(script_of, text) if s]
    return score >= 0.9 and len(scripts) >= 3 and scripts.count("latin") >= 0.9 * len(scripts)


def _pad_width(crop: np.ndarray) -> np.ndarray:
    """Pad a line on the right to a width of a whole number of ``WIDTH_STEP`` heights.

    The recognisers then see only a few input sizes, and ONNX Runtime runs sizes it has seen
    before several times faster.
    """
    h, w = crop.shape[:2]
    width = math.ceil(w / (WIDTH_STEP * h)) * WIDTH_STEP * h
    if width == w:
        return crop
    edge = np.concatenate([crop[0], crop[-1], crop[:, -1]])
    padding = np.empty((h, width - w, 3), dtype=crop.dtype)
    padding[:] = np.median(edge, axis=0)
    return np.concatenate([crop, padding], axis=1)


def _bgr(image: Image.Image) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])


def _steep(corners: np.ndarray) -> bool:
    """A line of text running more up or down the picture than across it, like a road's name
    seen from above. Its crop may come out upside down, depending on which way it reads."""
    along = max(corners[1] - corners[0], corners[3] - corners[0], key=np.linalg.norm)
    return abs(along[1]) > abs(along[0])


@contextmanager
def _models_lock() -> Iterator[None]:
    """Hold RapidOCR's model folder for this process alone while it loads, and maybe downloads,
    its models. Bots started together on a new computer otherwise download the same file at once,
    each writing over the other, and leave it garbled."""
    import rapidocr

    folder = Path(rapidocr.__file__).parent / "models"
    folder.mkdir(exist_ok=True)
    with open(folder / ".download.lock", "a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)  # it locks bytes from where the file stands
            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)  # gives up after 10 s
                    break
                except OSError:
                    continue
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)


class SignReader:
    def __init__(
        self, models: Sequence[str] | None = None, min_score: float = 0.8, threads: int = -1
    ) -> None:
        """``threads`` is how many CPU threads each model may use (-1 = as many as it likes)."""
        import importlib.util

        from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR
        from rapidocr.utils.download_file import DownloadFileException

        if models is None:  # right-to-left Arabic needs python-bidi to come out in reading order
            models = [m for m in RECOGNISERS if m != "arabic" or importlib.util.find_spec("bidi")]

        def engine(model: str) -> RapidOCR:
            return RapidOCR(
                params={
                    "Global.log_level": "critical",
                    "Det.engine_type": EngineType("onnxruntime"),
                    "Det.lang_type": LangDet("ch"),
                    "Det.model_type": ModelType("mobile"),
                    "Det.ocr_version": OCRVersion("PP-OCRv5"),
                    "Det.limit_type": "max",  # don't blow small copies back up
                    "Rec.engine_type": EngineType("onnxruntime"),
                    "Rec.lang_type": LangRec(model),
                    "Rec.model_type": ModelType("mobile"),
                    "Rec.ocr_version": OCRVersion("PP-OCRv5"),
                    "EngineConfig.onnxruntime.intra_op_num_threads": threads,
                }
            )

        try:
            with _models_lock():
                try:
                    engines = {model: engine(model) for model in models}
                except Exception as error:  # noqa: BLE001 - ONNX Runtime's, of a kind only it can import
                    if type(error).__name__ != "InvalidProtobuf":
                        raise
                    # A model file left half written, as by a download cut off. RapidOCR checks
                    # each file against its checksum, so it fetches that one again.
                    engines = {model: engine(model) for model in models}
        except (DownloadFileException, OSError) as error:  # it fetches them the first time
            raise ConnectionError("Couldn't download the sign reader.") from error
        self._detect = engines[models[0]].text_det
        self._recognisers = {model: e.text_rec for model, e in engines.items()}
        self.min_score = min_score

    def read(
        self, images: Sequence[Image.Image], min_box_score: float = MIN_BOX_SCORE
    ) -> list[TextLine]:
        """Every line of text confidently read in ``images``, looking for it with at least
        ``min_box_score`` confidence."""
        from rapidocr.ch_ppocr_rec import TextRecInput
        from rapidocr.utils.process_img import get_rotate_crop_image

        crops, owners = [], []  # a line of text running up the picture gets two crops
        boxes = [
            (image, box)
            for image in map(_bgr, images)
            for box in self._find_lines(image, min_box_score)
        ]
        for line, (bgr, box) in enumerate(boxes):
            crop = get_rotate_crop_image(bgr, box)
            turns = [crop, np.ascontiguousarray(np.rot90(crop, 2))] if _steep(box) else [crop]
            crops += [_pad_width(turned) for turned in turns]
            owners += [line] * len(turns)
        readings: list[list[tuple[str, str, float]]] = [[] for _ in crops]
        pending = list(range(len(crops)))
        for model, recognise in self._recognisers.items():
            if not pending:
                break
            result = recognise(TextRecInput(img=[crops[i] for i in pending]))
            for i, text, score in zip(pending, result.txts, result.scores, strict=True):
                readings[i].append((RECOGNISERS[model], text, float(score)))
            if model == "latin":  # most signs are Latin; only puzzle over the rest
                pending = [i for i in pending if not _plainly_latin(*readings[i][-1][1:])]
        per_line: dict[int, list[tuple[str, str, float]]] = {}
        for owner, reading in zip(owners, readings, strict=True):
            per_line.setdefault(owner, []).extend(reading)
        lines = (pick_reading(r, self.min_score) for r in per_line.values())
        return [line for line in lines if line and not _NOT_A_SIGN.search(line.text)]

    def read_line(self, image: Image.Image, whole: bool = True) -> str:
        """What a small crop around one short line of text says, like a multiplayer round's
        timer, in Latin letters and digits: everything found in it, or else, with ``whole``,
        the whole crop read as one line. Unlike :meth:`read`, short runs of digits count."""
        from rapidocr.ch_ppocr_rec import TextRecInput
        from rapidocr.utils.process_img import get_rotate_crop_image

        bgr = _bgr(image)
        crops = [get_rotate_crop_image(bgr, box) for box in self._find_lines(bgr, 0.5)]
        if not crops and whole:
            crops = [bgr]
        if not crops:
            return ""
        recognise = self._recognisers.get("latin") or next(iter(self._recognisers.values()))
        result = recognise(TextRecInput(img=[_pad_width(crop) for crop in crops]))
        return " ".join(str(text) for text in result.txts or ())

    def words(self, image: Image.Image, min_score: float = 0.5) -> list[Word]:
        """Every line of text in ``image``, read in Latin letters and digits, and where it is:
        for finding the game's own words on screen, like Menu and Guess."""
        from rapidocr.ch_ppocr_rec import TextRecInput
        from rapidocr.utils.process_img import get_rotate_crop_image

        bgr = _bgr(image)
        h, w = bgr.shape[:2]
        scale = min(1.0, WORDS_WIDTH / w)
        small = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        found = self._detect(small if scale < 1 else bgr)
        if found.boxes is None:
            return []
        boxes = [np.asarray(box, dtype=np.float32) / scale for box in found.boxes]
        crops = [_pad_width(get_rotate_crop_image(bgr, box)) for box in boxes]
        recognise = self._recognisers.get("latin") or next(iter(self._recognisers.values()))
        result = recognise(TextRecInput(img=crops))
        words = []
        for box, text, score in zip(boxes, result.txts, result.scores, strict=True):
            if score < min_score or not str(text).strip():
                continue
            (x0, y0), (x1, y1) = box.min(axis=0), box.max(axis=0)
            region = Region(round(x0), round(y0), max(round(x1 - x0), 1), max(round(y1 - y0), 1))
            words.append(Word(str(text).strip(), region))
        return words

    def _find_lines(self, bgr: np.ndarray, min_box_score: float) -> list[np.ndarray]:
        """Corners of the biggest confidently detected lines of text, in full-size pixels."""
        h, w = bgr.shape[:2]
        scale = min(1.0, DETECT_WIDTH / w)
        small = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        found = self._detect(small if scale < 1 else bgr)
        if found.boxes is None:
            return []
        boxes = []
        for box, score in zip(found.boxes, found.scores, strict=True):
            corners = np.asarray(box, dtype=np.float32) / scale
            sides = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
            if score >= min_box_score and sides.min() >= MIN_TEXT_HEIGHT:
                boxes.append(corners)
        boxes.sort(key=lambda corners: -cv2.contourArea(corners))
        return boxes[:MAX_LINES]
