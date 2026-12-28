"""
API FastAPI — OCR-Based Information Extraction
==============================================
Lancement (depuis la racine du projet) :
    uvicorn api.main:app --reload
Puis ouvrir http://localhost:8000  (documentation Swagger : http://localhost:8000/docs)
"""
from __future__ import annotations

import json
import os
import sys
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ocr_pipeline.ocr import tesseract_version  # noqa: E402
from ocr_pipeline.pipeline import MODEL_PATH, get_model, process_document  # noqa: E402

WEB_DIR = os.path.join(ROOT, "web")
DATA_DIR = os.path.join(ROOT, "data")
SAMPLES_DIR = os.path.join(DATA_DIR, "samples")
ALLOWED = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".pdf"}
MAX_BYTES = 20 * 1024 * 1024

app = FastAPI(
    title="OCR Receipts — Extraction d'informations",
    description="Prétraitement (150 DPI, deskew) → Tesseract OCR (CPU) → Regex / classifieur → JSON",
    version="1.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.on_event("startup")
def _warmup():
    get_model()  # charge (ou ré-entraîne si besoin) le classifieur au démarrage


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(os.path.join(WEB_DIR, "index.html"))


@app.get("/api/health", tags=["système"])
def health():
    """État du service : version de Tesseract et présence du modèle."""
    return {"status": "ok", "tesseract": tesseract_version(),
            "model_loaded": get_model() is not None}


@app.post("/api/extract", tags=["extraction"])
async def extract(file: UploadFile = File(..., description="Image ou PDF d'un ticket / d'une facture"),
                  method: Literal["ml", "regex"] = Query("ml", description="Méthode d'extraction"),
                  images: bool = Query(True, description="Renvoyer les images intermédiaires (base64)")):
    """Extrait company, address, date, total et numéro de facture d'un document."""
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext and ext not in ALLOWED:
        raise HTTPException(415, f"Format non supporté : {ext}")
    data = await file.read()
    if not data:
        raise HTTPException(400, "Fichier vide")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Fichier trop volumineux (20 Mo max)")
    try:
        return process_document(data, file.filename or "", method=method, with_images=images)
    except Exception as e:  # image illisible, PDF corrompu, Tesseract absent…
        raise HTTPException(422, f"Traitement impossible : {e}")


@app.get("/api/metrics", tags=["évaluation"])
def metrics():
    """Scores obtenus sur le jeu de test SROIE (générés par scripts/train_eval.py)."""
    path = os.path.join(DATA_DIR, "metrics.json")
    if not os.path.exists(path):
        raise HTTPException(404, "metrics.json absent : lancez scripts/train_eval.py")
    return json.load(open(path, encoding="utf-8"))


@app.get("/api/samples", tags=["exemples"])
def samples():
    """Liste des tickets d'exemple (jeu de test SROIE) avec leur vérité terrain."""
    gt_path = os.path.join(SAMPLES_DIR, "ground_truth.json")
    gt = json.load(open(gt_path, encoding="utf-8")) if os.path.exists(gt_path) else {}
    files = sorted(f for f in os.listdir(SAMPLES_DIR) if os.path.splitext(f)[1].lower() in ALLOWED)
    return [{"name": f, "url": f"/samples/{f}", "ground_truth": gt.get(os.path.splitext(f)[0])}
            for f in files]


app.mount("/samples", StaticFiles(directory=SAMPLES_DIR), name="samples")
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
