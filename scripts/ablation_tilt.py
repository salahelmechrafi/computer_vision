"""OCR sur des tickets inclinés artificiellement (5°) : avec ou sans redressement."""
import sys, os, json, csv
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ocr_pipeline.preprocessing import PreprocessConfig, load_path, preprocess, to_gray, rotate
from ocr_pipeline.ocr import run_ocr
SROIE = sys.argv[1]; N = int(sys.argv[2]); ANGLE = 5
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ids = json.load(open(os.path.join(ROOT, "data", "split.json")))["test"][:N]
def gt_tokens(i):
    toks = []
    for row in open(f"{SROIE}/box/{i}.csv", encoding="utf-8", errors="ignore"):
        p = row.rstrip("\n").split(",", 8)
        if len(p) == 9: toks += p[8].upper().split()
    return Counter(toks)
rows = []
for name, desk in [(f"F. incliné {ANGLE}°, sans redressement", False), (f"G. incliné {ANGLE}°, avec redressement", True)]:
    tp = fp = fn = 0
    for i in ids:
        g = rotate(to_gray(load_path(f"{SROIE}/img/{i}.jpg")[0]), ANGLE)
        im = preprocess(g, PreprocessConfig(0, desk, False)).image
        pred = Counter(run_ocr(im).text.upper().split()); gt = gt_tokens(i)
        inter = sum((pred & gt).values()); tp += inter; fp += sum(pred.values()) - inter; fn += sum(gt.values()) - inter
    P, R = tp / (tp + fp), tp / (tp + fn)
    rows.append({"configuration": name, "precision": round(P, 4), "rappel": round(R, 4), "f1": round(2*P*R/(P+R), 4), "n": len(ids)})
    print(rows[-1], flush=True)
with open(os.path.join(ROOT, "data", "ablation_tilt.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
