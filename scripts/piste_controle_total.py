"""
Piste d'amélioration : vérifier le total par le calcul.

Un ticket payé en espèces indique souvent le montant reçu et la monnaie rendue.
Leur différence doit donner le total. Si elle contredit le total extrait, on la
prend à sa place.

Mesuré sur les 501 tickets d'ENTRAÎNEMENT, en validation croisée (5 plis, mêmes
plis que scripts/validation_croisee.py) : le classifieur ne voit jamais le ticket évalué.

    python scripts/piste_controle_total.py

Produit data/piste_controle_total.json. Cette règle n'est pas activée dans l'application.
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ocr_pipeline.extractors import LineClassifier, RegexExtractor, field_match, find_amounts, fmt_amount, norm
from scripts.train_eval import load_dataset, split_ids
from scripts.validation_croisee import empreintes, plis

RECU = re.compile(r"\b(CASH|TENDER(ED)?|PAID|PAYMENT|RECEIVED|AMOUNT\s*PAID)\b")
RENDU = re.compile(r"\b(CHANGE|BALANCE|KEMBALI|BAKI)\b")


def total_calcule(ocr):
    """Montant reçu - monnaie rendue, ou None si l'un des deux n'est pas lu."""
    recu = rendu = None
    for ligne in ocr.lines:
        texte = norm(ligne.text)
        montants = find_amounts(texte)
        if not montants:
            continue
        if RENDU.search(texte):
            rendu = montants[-1] if rendu is None else rendu
        elif RECU.search(texte):
            recu = montants[-1]
    if recu is None or rendu is None or recu - rendu <= 0:
        return None
    return round(recu - rendu, 2)


def main():
    ocrs, keys = load_dataset()
    train_ids, _ = split_ids(list(ocrs))
    bilan = {n: {"avant": 0, "apres": 0, "corriges": 0, "abimes": 0} for n in ("regex", "classifieur")}
    lus = 0
    for tr, va in plis(train_ids, empreintes(list(ocrs))):
        modele = LineClassifier().fit([ocrs[i] for i in tr], [keys[i] for i in tr])
        for i in va:
            vrai, calcul = keys[i].get("total", ""), total_calcule(ocrs[i])
            lus += calcul is not None
            for nom, ext in (("regex", RegexExtractor()), ("classifieur", modele)):
                avant = ext.extract(ocrs[i])["total"]
                apres = fmt_amount(calcul) if calcul is not None else avant
                a, b = field_match("total", avant, vrai), field_match("total", apres, vrai)
                d = bilan[nom]
                d["avant"] += a; d["apres"] += b; d["corriges"] += b and not a; d["abimes"] += a and not b
    n = len(train_ids)
    out = {"n": n, "recu_et_rendu_lus": lus,
           **{nom: {"avant": round(d["avant"] / n, 6), "apres": round(d["apres"] / n, 6),
                    "corriges": int(d["corriges"]), "abimes": int(d["abimes"])} for nom, d in bilan.items()}}
    json.dump(out, open(os.path.join(ROOT, "data", "piste_controle_total.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print("Ticket 005 : calculé", total_calcule(ocrs["005"]), "| vérité", keys["005"]["total"])


if __name__ == "__main__":
    main()
