"""
Pipeline de bout en bout : document → prétraitement → OCR → extraction → JSON.
Utilisé à la fois par le notebook, l'API FastAPI et la ligne de commande.

    python -m ocr_pipeline.pipeline facture.pdf --method ml
"""
from __future__ import annotations

import base64
import os
import time

import cv2
import joblib
import numpy as np

from .extractors import LineClassifier, RegexExtractor, parse_date
from .ocr import OcrResult, run_ocr
from .preprocessing import PreprocessConfig, load_document, preprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "models", "line_classifier.joblib")

_model: LineClassifier | None = None


def get_model() -> LineClassifier:
    """Charge le classifieur ; s'il est absent ou incompatible (autre version de
    scikit-learn), il est ré-entraîné en quelques secondes à partir de data/."""
    global _model
    if _model is None:
        try:
            _model = joblib.load(MODEL_PATH)
        except Exception as e:  # fichier absent, version de scikit-learn différente…
            print(f"[ocr_pipeline] modèle non chargé ({e.__class__.__name__}) → ré-entraînement…")
            _model = train_default_model()
    return _model


def train_default_model() -> LineClassifier:
    import sys
    sys.path.insert(0, ROOT)
    from scripts.train_eval import load_dataset, split_ids
    ocrs, keys = load_dataset()
    train_ids, _ = split_ids(list(ocrs))
    m = LineClassifier().fit([ocrs[i] for i in train_ids], [keys[i] for i in train_ids])
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(m, MODEL_PATH)
    return m


def get_extractor(method: str):
    return get_model() if method == "ml" else RegexExtractor()


def _b64(img: np.ndarray, max_w: int = 700) -> str:
    if img.shape[1] > max_w:
        f = max_w / img.shape[1]
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def draw_boxes(img: np.ndarray, ocr: OcrResult, labels: list[str] | None = None) -> np.ndarray:
    colors = {"company": (40, 40, 220), "address": (200, 120, 0), "date": (0, 160, 0),
              "total": (0, 120, 255), "other": (150, 150, 150)}
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    for k, l in enumerate(ocr.lines):
        lab = labels[k] if labels else "other"
        cv2.rectangle(vis, (l.x, l.y), (l.x + l.w, l.y + l.h), colors.get(lab, (150, 150, 150)),
                      2 if lab != "other" else 1)
    return vis


def process_document(data: bytes, filename: str = "", method: str = "ml",
                     cfg: PreprocessConfig | None = None, with_images: bool = False) -> dict:
    t0 = time.time()
    pages = load_document(data, filename)
    out_pages = []
    extractor = get_extractor(method)
    for p_idx, page in enumerate(pages):
        t = time.time()
        pre = preprocess(page, cfg, keep_steps=with_images)
        t_pre = time.time() - t
        t = time.time()
        ocr = run_ocr(pre.image)
        t_ocr = time.time() - t
        t = time.time()
        fields = extractor.extract(ocr)
        t_ext = time.time() - t
        other = get_extractor("regex" if method == "ml" else "ml").extract(ocr)
        for f in (fields, other):
            d = parse_date(f.get("date", ""))
            f["date_iso"] = d.isoformat() if d else ""

        line_labels = None
        if method == "ml" and ocr.lines:
            m = get_model()
            P = m.predict_proba_lines(ocr)
            line_labels = [m.clf.classes_[i] for i in P.argmax(1)]

        page_out = {
            "page": p_idx + 1,
            "fields": fields,
            "comparison": {method: fields, ("regex" if method == "ml" else "ml"): other},
            "angle": pre.angle,
            "text": ocr.text,
            "lines": [dict(l.to_dict(), label=(line_labels[k] if line_labels else None))
                      for k, l in enumerate(ocr.lines)],
            "timings_ms": {"preprocess": round(t_pre * 1000), "ocr": round(t_ocr * 1000),
                           "extraction": round(t_ext * 1000)},
        }
        if with_images:
            imgs = {k: _b64(v) for k, v in pre.steps.items()}
            imgs["boites_ocr"] = _b64(draw_boxes(pre.image, ocr, line_labels))
            page_out["images"] = imgs
        out_pages.append(page_out)

    # champs du document = premier champ non vide trouvé sur les pages
    merged = {}
    for k in ["company", "address", "date", "date_iso", "total", "invoice_no"]:
        merged[k] = next((p["fields"].get(k) for p in out_pages if p["fields"].get(k)), "")
    return {"filename": filename, "method": method, "n_pages": len(pages),
            "fields": merged, "comparison": out_pages[0]["comparison"] if out_pages else {},
            "pages": out_pages,
            "total_ms": round((time.time() - t0) * 1000)}


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser(description="Extraction d'informations d'un ticket / d'une facture")
    ap.add_argument("path")
    ap.add_argument("--method", choices=["regex", "ml"], default="ml")
    a = ap.parse_args()
    with open(a.path, "rb") as f:
        r = process_document(f.read(), a.path, a.method)
    print(json.dumps(r["fields"], ensure_ascii=False, indent=2))
