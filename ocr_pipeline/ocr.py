"""
Phase 2 — Extraction de caractéristiques : OCR Tesseract (CPU)
===============================================================
Tesseract renvoie des mots avec leur boîte et leur confiance ; on les regroupe
en lignes (bloc / paragraphe / ligne) pour obtenir le texte brut structuré.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, asdict

import numpy as np
import pytesseract

DEFAULT_CONFIG = "--oem 1 --psm 6"


def _configure_tesseract() -> None:
    """Trouve tesseract.exe sous Windows s'il n'est pas dans le PATH."""
    env = os.environ.get("TESSERACT_CMD")
    if env:
        pytesseract.pytesseract.tesseract_cmd = env
        return
    if shutil.which("tesseract"):
        return
    for cand in (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                 r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                 os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe")):
        if os.path.exists(cand):
            pytesseract.pytesseract.tesseract_cmd = cand
            return


_configure_tesseract()


@dataclass
class OcrLine:
    text: str
    x: int
    y: int
    w: int
    h: int
    conf: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class OcrResult:
    lines: list[OcrLine]
    width: int
    height: int

    @property
    def text(self) -> str:
        return "\n".join(l.text for l in self.lines)

    def to_dict(self) -> dict:
        return {"width": self.width, "height": self.height,
                "lines": [l.to_dict() for l in self.lines]}

    @classmethod
    def from_dict(cls, d: dict) -> "OcrResult":
        return cls(lines=[OcrLine(**l) for l in d["lines"]], width=d["width"], height=d["height"])


def tesseract_version() -> str:
    try:
        return str(pytesseract.get_tesseract_version())
    except Exception:
        return "introuvable"


def run_ocr(image: np.ndarray, config: str = DEFAULT_CONFIG, lang: str = "eng") -> OcrResult:
    data = pytesseract.image_to_data(image, lang=lang, config=config,
                                     output_type=pytesseract.Output.DICT)
    groups: dict[tuple, list[int]] = {}
    for i, word in enumerate(data["text"]):
        if not word or not word.strip():
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        groups.setdefault(key, []).append(i)

    lines = []
    for idx in groups.values():
        idx.sort(key=lambda i: data["left"][i])
        words = [data["text"][i].strip() for i in idx]
        xs = [data["left"][i] for i in idx]
        ys = [data["top"][i] for i in idx]
        x2 = [data["left"][i] + data["width"][i] for i in idx]
        y2 = [data["top"][i] + data["height"][i] for i in idx]
        confs = [float(data["conf"][i]) for i in idx if float(data["conf"][i]) >= 0]
        lines.append(OcrLine(text=" ".join(words), x=min(xs), y=min(ys),
                             w=max(x2) - min(xs), h=max(y2) - min(ys),
                             conf=round(float(np.mean(confs)) if confs else 0.0, 1)))
    lines.sort(key=lambda l: (l.y, l.x))
    h, w = image.shape[:2]
    return OcrResult(lines=lines, width=w, height=h)
