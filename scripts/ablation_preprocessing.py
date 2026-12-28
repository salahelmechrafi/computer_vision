"""Compare plusieurs configurations de prétraitement / Tesseract (F1 au niveau des mots)."""
import sys, os, json, glob, time, csv
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ocr_pipeline.preprocessing import PreprocessConfig, load_path, preprocess, to_gray
from ocr_pipeline.ocr import run_ocr

SROIE = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 60
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ids = json.load(open(os.path.join(ROOT, "data", "split.json")))["test"][:N]

def gt_tokens(i):
    toks = []
    for row in open(f"{SROIE}/box/{i}.csv", encoding="utf-8", errors="ignore"):
        p = row.rstrip("\n").split(",", 8)
        if len(p) == 9: toks += p[8].upper().split()
    return Counter(toks)

CONFIGS = {
    "A. Brut (niveaux de gris)":            (None, "--oem 1 --psm 6"),
    "B. + redressement":                    (PreprocessConfig(0, True, False), "--oem 1 --psm 6"),
    "C. + redressement + binarisation":     (PreprocessConfig(0, True, True), "--oem 1 --psm 6"),
    "D. + agrandissement x2 + redressement": (PreprocessConfig(1000, True, False), "--oem 1 --psm 6"),
    "E. redressement, psm 4":               (PreprocessConfig(0, True, False), "--oem 1 --psm 4"),
}
rows = []
for name, (cfg, tc) in CONFIGS.items():
    tp = fp = fn = 0; t = time.time()
    for i in ids:
        img = load_path(f"{SROIE}/img/{i}.jpg")[0]
        im = to_gray(img) if cfg is None else preprocess(img, cfg).image
        pred = Counter(run_ocr(im, tc).text.upper().split()); gt = gt_tokens(i)
        inter = sum((pred & gt).values()); tp += inter
        fp += sum(pred.values()) - inter; fn += sum(gt.values()) - inter
    P, R = tp / (tp + fp), tp / (tp + fn)
    rows.append({"configuration": name, "precision": round(P, 4), "rappel": round(R, 4),
                 "f1": round(2 * P * R / (P + R), 4), "sec_par_image": round((time.time() - t) / len(ids), 3)})
    print(rows[-1], flush=True)
with open(os.path.join(ROOT, "data", "ablation_preprocessing.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
