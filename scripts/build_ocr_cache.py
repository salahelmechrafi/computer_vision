"""Exécute prétraitement + Tesseract sur tout SROIE et met en cache le résultat (JSON)."""
import sys, os, glob, json, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ocr_pipeline.preprocessing import load_path, preprocess
from ocr_pipeline.ocr import run_ocr

SRC = sys.argv[1]; OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)

def job(path):
    i = os.path.basename(path)[:-4]
    dst = os.path.join(OUT, i + ".json")
    if os.path.exists(dst): return
    t = time.time()
    r = preprocess(load_path(path)[0])
    o = run_ocr(r.image).to_dict()
    o.update(id=i, angle=r.angle, seconds=round(time.time() - t, 3))
    json.dump(o, open(dst, "w"), ensure_ascii=False)

if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(SRC, "*.jpg")))
    with Pool(2) as p:
        for k, _ in enumerate(p.imap_unordered(job, files), 1):
            if k % 100 == 0: print(k, flush=True)
    print("done", len(os.listdir(OUT)))
