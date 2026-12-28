"""
Phase 1 — Prétraitement
=======================
- Chargement d'un document (image ou PDF). Les pages PDF sont rendues à 150 DPI.
- Passage en niveaux de gris, agrandissement des petits scans.
- Correction de l'inclinaison (deskew) par profil de projection.
- Binarisation optionnelle (Otsu).
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

PDF_DPI = 150


# --------------------------------------------------------------------------- #
# Chargement
# --------------------------------------------------------------------------- #
def load_document(data: bytes, filename: str = "") -> list[np.ndarray]:
    """Retourne la liste des pages sous forme d'images BGR (numpy)."""
    is_pdf = filename.lower().endswith(".pdf") or data[:4] == b"%PDF"
    if is_pdf:
        return pdf_to_images(data, dpi=PDF_DPI)
    img = Image.open(io.BytesIO(data)).convert("RGB")
    return [cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)]


def load_path(path: str) -> list[np.ndarray]:
    with open(path, "rb") as f:
        return load_document(f.read(), path)


def pdf_to_images(data: bytes, dpi: int = PDF_DPI) -> list[np.ndarray]:
    """Convertit chaque page d'un PDF en image (PyMuPDF : pas besoin de Poppler)."""
    import pymupdf

    pages = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            pix = page.get_pixmap(dpi=dpi)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n == 4:
                arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
            elif pix.n == 3:
                arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            else:
                arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            pages.append(arr)
    return pages


# --------------------------------------------------------------------------- #
# Opérations élémentaires
# --------------------------------------------------------------------------- #
def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def upscale(gray: np.ndarray, min_width: int = 0) -> tuple[np.ndarray, float]:
    """Agrandit les petites images (les scans SROIE font ~460 px de large)."""
    h, w = gray.shape[:2]
    if not min_width or w >= min_width:
        return gray, 1.0
    scale = min_width / w
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC), scale


def binarize(gray: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return bw


def rotate(img: np.ndarray, angle: float) -> np.ndarray:
    """Rotation autour du centre, en agrandissant le canevas (fond blanc)."""
    if abs(angle) < 1e-3:
        return img
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    border = 255 if img.ndim == 2 else (255, 255, 255)
    return cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def estimate_skew(gray: np.ndarray, max_angle: float = 10.0, step: float = 0.25) -> float:
    """
    Estime l'angle d'inclinaison par la méthode du profil de projection :
    on teste des rotations et on garde celle qui rend les lignes de texte
    les plus « nettes » (variance maximale de la projection horizontale).
    """
    small = gray
    if gray.shape[1] > 800:
        f = 800 / gray.shape[1]
        small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    _, inv = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    def score(a: float) -> float:
        h, w = inv.shape
        m = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        r = cv2.warpAffine(inv, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        proj = r.sum(axis=1, dtype=np.float64)
        return float(np.var(np.diff(proj)))

    # recherche grossière puis fine
    coarse = np.arange(-max_angle, max_angle + 1e-9, 1.0)
    best = max(coarse, key=score)
    fine = np.arange(best - 1, best + 1 + 1e-9, step)
    best = max(fine, key=score)
    return float(round(best, 2))


# --------------------------------------------------------------------------- #
# Pipeline complet
# --------------------------------------------------------------------------- #
@dataclass
class PreprocessConfig:
    upscale_min_width: int = 0          # 0 = pas d'agrandissement (dégrade Tesseract sur SROIE)
    deskew: bool = True
    binarize: bool = False


@dataclass
class PreprocessResult:
    image: np.ndarray                 # image finale envoyée à l'OCR
    angle: float = 0.0                # angle corrigé (degrés)
    scale: float = 1.0
    steps: dict = field(default_factory=dict)  # images intermédiaires (pour l'UI)


def preprocess(img: np.ndarray, cfg: PreprocessConfig | None = None,
               keep_steps: bool = False) -> PreprocessResult:
    cfg = cfg or PreprocessConfig()
    steps = {}
    if keep_steps:
        steps["original"] = img
    gray = to_gray(img)
    gray, scale = upscale(gray, cfg.upscale_min_width)
    if keep_steps:
        steps["gris"] = gray
    angle = 0.0
    if cfg.deskew:
        angle = estimate_skew(gray)
        if abs(angle) >= 0.25:
            gray = rotate(gray, angle)
        else:
            angle = 0.0
        if keep_steps:
            steps["redressee"] = gray
    out = gray
    if cfg.binarize:
        out = binarize(gray)
        if keep_steps:
            steps["binarisee"] = out
    return PreprocessResult(image=out, angle=angle, scale=scale, steps=steps)
