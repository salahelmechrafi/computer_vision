"""
Entraîne le classifieur de lignes et évalue les deux méthodes (Regex vs ML).

    python scripts/train_eval.py
        → utilise data/ocr_cache.json.gz (OCR déjà calculé) + data/sroie_keys.json (vérité terrain)

    python scripts/train_eval.py --cache data/ocr_cache --keys <SROIE>/key
        → après avoir relancé l'OCR avec scripts/build_ocr_cache.py

Produit :
    data/split.json                     découpage train / test
    models/line_classifier.joblib       modèle entraîné
    data/metrics.json                   scores (servis par l'API sur /metrics)
    data/predictions_test.csv           prédictions détaillées sur le test
"""
import argparse
import csv
import glob
import json
import os
import random
import sys

import joblib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ocr_pipeline.extractors import (FIELDS, LineClassifier, RegexExtractor, field_match,
                                     field_similarity, label_lines, line_features, ocr_ceiling)
from ocr_pipeline.ocr import OcrResult


def load_dataset(cache=None, key_dir=None):
    """Retourne deux dictionnaires {id: OcrResult} et {id: vérité terrain}."""
    import gzip
    if cache and os.path.isdir(cache):
        raw = {os.path.basename(p)[:-5]: json.load(open(p, encoding="utf-8"))
               for p in glob.glob(os.path.join(cache, "*.json"))}
    else:
        raw = json.load(gzip.open(os.path.join(ROOT, "data", "ocr_cache.json.gz"), "rt", encoding="utf-8"))
    if key_dir and os.path.isdir(key_dir):
        keys = {os.path.splitext(os.path.basename(p))[0]: json.load(open(p, encoding="utf-8"))
                for p in glob.glob(os.path.join(key_dir, "*"))}
    else:
        keys = json.load(open(os.path.join(ROOT, "data", "sroie_keys.json"), encoding="utf-8"))
    ocrs = {i: OcrResult.from_dict(d) for i, d in raw.items() if i in keys}
    return ocrs, keys


def split_ids(ids, test_ratio=0.2, seed=42):
    ids = sorted(ids)
    shuffled = ids[:]
    random.Random(seed).shuffle(shuffled)
    n_test = int(len(ids) * test_ratio)
    return sorted(shuffled[n_test:]), sorted(shuffled[:n_test])


def evaluate(extractor, ocrs, keys, ids):
    rows, scores = [], {f: {"exact": [], "sim": []} for f in FIELDS}
    for i, o, k in zip(ids, ocrs, keys):
        p = extractor.extract(o)
        row = {"id": i}
        for f in FIELDS:
            g = k.get(f, "")
            ok = field_match(f, p.get(f, ""), g)
            scores[f]["exact"].append(ok)
            scores[f]["sim"].append(field_similarity(p.get(f, ""), g))
            row[f + "_pred"], row[f + "_gt"], row[f + "_ok"] = p.get(f, ""), g, int(ok)
        row["invoice_no_pred"] = p.get("invoice_no", "")
        rows.append(row)
    summary = {f: {"exact_match": round(float(np.mean(s["exact"])), 4),
                   "similarity": round(float(np.mean(s["sim"])), 4)} for f, s in scores.items()}
    summary["mean_exact_match"] = round(float(np.mean([summary[f]["exact_match"] for f in FIELDS])), 4)
    summary["all_fields_correct"] = round(float(np.mean(
        [all(scores[f]["exact"][n] for f in FIELDS) for n in range(len(ids))])), 4)
    return summary, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=None, help="dossier de JSON OCR (sinon data/ocr_cache.json.gz)")
    ap.add_argument("--keys", default=None, help="dossier key/ de SROIE (sinon data/sroie_keys.json)")
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    ocrs, keys = load_dataset(a.cache, a.keys)
    train_ids, test_ids = split_ids(list(ocrs), a.test_ratio, a.seed)
    json.dump({"train": train_ids, "test": test_ids}, open(os.path.join(ROOT, "data", "split.json"), "w"))
    tr_o, tr_k = [ocrs[i] for i in train_ids], [keys[i] for i in train_ids]
    te_o, te_k = [ocrs[i] for i in test_ids], [keys[i] for i in test_ids]

    # --- classification des lignes (diagnostic)
    model = LineClassifier().fit(tr_o, tr_k)
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    joblib.dump(model, os.path.join(ROOT, "models", "line_classifier.joblib"))

    from sklearn.metrics import classification_report
    y_true, y_pred = [], []
    for o, k in zip(te_o, te_k):
        if not o.lines:
            continue
        y_true += label_lines(o, k)
        P = model.predict_proba_lines(o)
        y_pred += [model.clf.classes_[j] for j in P.argmax(1)]
    line_report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    print(classification_report(y_true, y_pred, zero_division=0))

    # --- extraction des champs
    results = {"n_train": len(train_ids), "n_test": len(test_ids), "line_classification": {
        k: {m: round(v, 4) for m, v in d.items()} if isinstance(d, dict) else round(d, 4)
        for k, d in line_report.items()}}
    all_rows = []
    for ext in (RegexExtractor(), model):
        summ, rows = evaluate(ext, te_o, te_k, test_ids)
        results[ext.name] = summ
        for r in rows:
            r["method"] = ext.name
        all_rows += rows
        print(ext.name, json.dumps(summ, indent=1))

    results["ocr_ceiling"] = {f: round(float(np.mean([ocr_ceiling(f, o, k.get(f, ""))
                                                      for o, k in zip(te_o, te_k)])), 4) for f in FIELDS}
    print("plafond OCR", results["ocr_ceiling"])
    json.dump(results, open(os.path.join(ROOT, "data", "metrics.json"), "w"), indent=2)
    with open(os.path.join(ROOT, "data", "predictions_test.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)


if __name__ == "__main__":
    main()
