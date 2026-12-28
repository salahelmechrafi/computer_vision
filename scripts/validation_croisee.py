"""
Contrôle de robustesse des scores.

1. Doublons : certains tickets SROIE sont des copies exactes. On mesure l'effet de ceux
   qui sont à la fois dans le test et dans l'entraînement.
2. Validation croisée (5 plis) sur les 501 tickets d'ENTRAÎNEMENT. Les règles et le
   classifieur ont été ajustés en observant des erreurs du jeu de TEST ; ces 501 tickets
   n'ont jamais servi à cela, l'estimation est donc plus fiable.
3. Avec --repeter N : la même validation croisée, refaite avec N tirages différents.
4. Avec --modeles : régression logistique et SVM linéaire comparés dans les mêmes plis.

    python scripts/validation_croisee.py                    environ 20 secondes
    python scripts/validation_croisee.py --repeter 8        environ 2 minutes
    python scripts/validation_croisee.py --modeles          environ 1 minute

data/empreintes.json contient l'empreinte MD5 de chaque image, pour garder les copies d'un
même ticket dans le même pli. Pour la recalculer : ajouter --images <dossier img/ de SROIE>.

Produit data/validation_croisee.json.
"""
import argparse
import hashlib
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ocr_pipeline.extractors import FIELDS, LineClassifier, RegexExtractor
from scripts.train_eval import evaluate, load_dataset, split_ids

EMPREINTES = os.path.join(ROOT, "data", "empreintes.json")


def empreintes(ids, img_dir=None):
    """{id: MD5 de l'image}. Deux tickets de même empreinte sont des copies."""
    if img_dir:
        md5 = {i: hashlib.md5(open(os.path.join(img_dir, i + ".jpg"), "rb").read()).hexdigest() for i in sorted(ids)}
        json.dump(md5, open(EMPREINTES, "w", encoding="utf-8"), indent=0)
        return md5
    return json.load(open(EMPREINTES, encoding="utf-8"))


def plis(train_ids, md5, tirage=0, k=5):
    """Découpe les tickets en k plis : liste de (apprentissage, validation)."""
    groupes = sorted({md5[i] for i in train_ids})
    random.Random(tirage).shuffle(groupes)
    out = []
    for j in range(k):
        s = set(groupes[j::k])
        out.append(([i for i in train_ids if md5[i] not in s], [i for i in train_ids if md5[i] in s]))
    return out


def svm_calibre():
    """Même représentation des lignes, avec un SVM linéaire dont les scores sont calibrés en probabilités."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.svm import LinearSVC
    m = LineClassifier()
    m.clf = CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced", max_iter=5000, random_state=0), cv=3)
    return m


METHODES = {"regex": RegexExtractor, "ml": LineClassifier}
MODELES = {"Régression logistique": LineClassifier, "SVM linéaire calibré": svm_calibre}


def validation(ocrs, keys, train_ids, md5, tirage=0, methodes=METHODES):
    """Exact match moyen de chaque méthode sur les 5 plis."""
    get = lambda ids: ([ocrs[i] for i in ids], [keys[i] for i in ids])
    per = {nom: defaultdict(list) for nom in methodes}
    for tr, va in plis(train_ids, md5, tirage):
        for nom, creer in methodes.items():
            ext = creer()
            if hasattr(ext, "fit"):
                ext.fit(*get(tr))
            _, lignes = evaluate(ext, *get(va), va)
            justes = {c: sum(l[c + "_ok"] for l in lignes) / len(va) for c in FIELDS}
            for c in FIELDS:
                per[nom][c].append((len(va), justes[c]))
            per[nom]["mean"].append((len(va), float(np.mean(list(justes.values())))))
    moy = lambda v: float(np.average([x for _, x in v], weights=[n for n, _ in v]))
    return {n: {**{c: round(moy(v), 6) for c, v in d.items()},
                "plis": [round(x, 6) for _, x in d["mean"]],
                "ecart_type_plis": round(float(np.std([x for _, x in d["mean"]], ddof=1)), 6)}
            for n, d in per.items()}


def main():
    ap = argparse.ArgumentParser(description="Doublons et validation croisée")
    ap.add_argument("--images", help="dossier img/ de SROIE, pour recalculer data/empreintes.json")
    ap.add_argument("--repeter", type=int, default=0, help="nombre de tirages supplémentaires à comparer")
    ap.add_argument("--modeles", action="store_true", help="comparer la régression logistique et le SVM")
    a = ap.parse_args()
    ocrs, keys = load_dataset()
    train_ids, test_ids = split_ids(list(ocrs))
    md5 = empreintes(list(ocrs), a.images)
    get = lambda ids: ([ocrs[i] for i in ids], [keys[i] for i in ids])
    chemin = os.path.join(ROOT, "data", "validation_croisee.json")
    out = {}

    connus = {md5[i] for i in train_ids}
    doublons = [i for i in test_ids if md5[i] in connus]
    propres = [i for i in test_ids if i not in doublons]
    modele = LineClassifier().fit(*get(train_ids))
    for nom, ids in (("test_complet", test_ids), ("test_sans_doublons", propres)):
        out[nom] = {"n": len(ids), "regex": evaluate(RegexExtractor(), *get(ids), ids)[0],
                    "ml": evaluate(modele, *get(ids), ids)[0]}
    out["test_sans_doublons"]["retires"] = doublons
    out["validation_croisee_501"] = validation(ocrs, keys, train_ids, md5)

    if a.repeter:
        lignes = []
        for t in range(a.repeter):
            v = validation(ocrs, keys, train_ids, md5, t)
            lignes.append({"tirage": t, "regex": v["regex"]["mean"], "ml": v["ml"]["mean"],
                           "plis_gagnes_par_ml": sum(m > r for m, r in zip(v["ml"]["plis"], v["regex"]["plis"]))})
            print("tirage", lignes[-1], flush=True)
        av = [l["ml"] - l["regex"] for l in lignes]
        out["repetitions"] = {"tirages": lignes, "avance_moyenne": round(float(np.mean(av)), 6),
                              "avance_min": round(min(av), 6), "avance_max": round(max(av), 6),
                              "plis_gagnes_par_ml": f"{sum(l['plis_gagnes_par_ml'] for l in lignes)}/{5 * a.repeter}"}
    if a.modeles:
        out["comparaison_modeles"] = validation(ocrs, keys, train_ids, md5, methodes=MODELES)
    if os.path.exists(chemin):                         # garder ce qui a déjà été calculé
        ancien = json.load(open(chemin, encoding="utf-8"))
        for cle in ("repetitions", "comparaison_modeles"):
            if cle in ancien and cle not in out:
                out[cle] = ancien[cle]

    json.dump(out, open(chemin, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    for k in ("test_complet", "test_sans_doublons"):
        print(k, out[k]["n"], {n: out[k][n]["mean_exact_match"] for n in ("regex", "ml")})
    print(json.dumps({k: v for k, v in out.items() if k not in ("test_complet", "test_sans_doublons")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
