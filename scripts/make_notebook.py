"""Génère notebook.ipynb (le notebook est ensuite exécuté avec nbconvert)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Sujet 4 : OCR-Based Information Extraction from Images and PDFs

**EMSI · 5IIR · Vision par ordinateur**, jeu de données **SROIE** (*Scanned Receipts OCR and Information Extraction*, ICDAR 2019)

Un ticket de caisse scanné n'est, pour la machine, qu'une matrice de pixels. Notre objectif est d'en extraire
automatiquement des **données structurées** : la raison sociale, l'adresse, la date, le montant total et, si elle
est présente, la référence de la facture. Pour y arriver, nous enchaînons quatre phases :

| Phase | Rôle | Outil |
|---|---|---|
| 1. Prétraitement | PDF → image 150 DPI, niveaux de gris, correction de l'inclinaison | PyMuPDF, OpenCV |
| 2. Extraction de caractéristiques | image → texte brut (lignes, boîtes, confiance) | Tesseract OCR (CPU) |
| 3. Apprentissage | règles **Regex** *vs* **classifieur de motifs textuels** | `re`, scikit-learn |
| 4. Reconnaissance | localisation des champs → JSON / CSV | pipeline complet |

Le même code (`ocr_pipeline/`) est utilisé par ce notebook et par l'application web FastAPI (`api/`, `web/`).
""")

code(r"""
import json, gzip, os, re, random, warnings
import numpy as np, pandas as pd, cv2
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

from ocr_pipeline.preprocessing import (load_path, load_document, preprocess, PreprocessConfig,
                                        estimate_skew, rotate, to_gray)
from ocr_pipeline.ocr import run_ocr, OcrResult, tesseract_version
from ocr_pipeline.extractors import (RegexExtractor, LineClassifier, FIELDS, find_dates, find_amounts,
                                     label_lines, line_features, field_match, ocr_ceiling)
from ocr_pipeline.pipeline import process_document, draw_boxes
from scripts.train_eval import load_dataset, split_ids, evaluate

# Palette des graphiques (validée pour le daltonisme)
C_REGEX, C_ML, C_CEIL = "#5b8fd6", "#1f5fae", "#c99a1e"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e9ee", "axes.axisbelow": True})
def show(imgs, titles, h=6):
    fig, ax = plt.subplots(1, len(imgs), figsize=(4.2 * len(imgs), h))
    for a, im, t in zip(np.atleast_1d(ax), imgs, titles):
        a.imshow(im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2RGB), cmap="gray")
        a.set_title(t, fontsize=10); a.axis("off")
    plt.tight_layout(); plt.show()

print("Tesseract :", tesseract_version())
""")

md(r"""
## 0. Le jeu de données SROIE

Chaque ticket est accompagné d'une **vérité terrain** pour quatre champs : `company`, `address`, `date`, `total`.
La version utilisée (626 tickets annotés, issue du dépôt public *zzzDavid/ICDAR-2019-SROIE*, données corrigées) est découpée
en **80 % entraînement / 20 % test** avec une graine fixe. Le texte OCR des 626 tickets a été pré-calculé
(`data/ocr_cache.json.gz`) afin que le notebook s'exécute en quelques secondes. La phase 2 montre comment il est produit.
""")

code(r"""
ocrs, keys = load_dataset()
train_ids, test_ids = split_ids(list(ocrs))
print(f"{len(ocrs)} tickets · {len(train_ids)} entraînement · {len(test_ids)} test")
df_keys = pd.DataFrame.from_dict(keys, orient="index")
df_keys.head()
""")

code(r"""
def shape(s): return re.sub(r"[A-Za-z]", "a", re.sub(r"\d", "9", s or ""))
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
d = df_keys["date"].map(shape).value_counts().head(8)[::-1]
ax[0].barh(d.index, d.values, color=C_ML, height=0.6); ax[0].set_title("Formats de date (9 = chiffre, a = lettre)")
for y, v in enumerate(d.values): ax[0].text(v + 3, y, v, va="center", fontsize=9)
t = df_keys["total"].map(shape).value_counts().head(8)[::-1]
ax[1].barh(t.index, t.values, color=C_ML, height=0.6); ax[1].set_title("Formats du total")
for y, v in enumerate(t.values): ax[1].text(v + 3, y, v, va="center", fontsize=9)
plt.tight_layout(); plt.show()
""")

md(r"""
On observe une **grande variabilité de formats** : `25/12/2018`, `25-12-18`, `25 DEC 2018`… et des totaux parfois
préfixés (`RM`, `$`). C'est exactement ce que nos expressions régulières devront absorber.
""")

md(r"""
## 1. Phase de prétraitement

Nous effectuons trois opérations :

1. **PDF → image à 150 DPI** : un compromis entre lisibilité pour Tesseract et coût de calcul. Nous utilisons PyMuPDF,
   qui ne demande aucune installation de Poppler sous Windows.
2. **Niveaux de gris** : la couleur n'apporte rien à la lecture du texte.
3. **Correction de l'inclinaison (deskew)** par **profil de projection**. On fait tourner l'image et on garde l'angle
   pour lequel la projection horizontale des pixels noirs est la plus « contrastée », c'est-à-dire quand les lignes
   de texte sont bien horizontales.
""")

code(r"""
img = load_path("data/samples/008.jpg")[0]
res = preprocess(img, keep_steps=True)
print("Angle détecté :", res.angle, "°")
show([res.steps["original"], res.steps["gris"], res.steps["redressee"]],
     ["Original", "Niveaux de gris", f"Redressée ({res.angle}°)"])
""")

md(r"""
**Test de robustesse du deskew.** On incline artificiellement un ticket de +7° puis on vérifie que l'algorithme
retrouve l'angle inverse.
""")

code(r"""
g = to_gray(load_path("data/samples/005.jpg")[0])
rows = []
for a in [-8, -5, -2, 3, 7]:
    tilted = rotate(g, a)
    rows.append({"angle appliqué": a, "angle estimé": estimate_skew(tilted)})
display(pd.DataFrame(rows))
tilted = rotate(g, 7); fixed = rotate(tilted, estimate_skew(tilted))
show([tilted, fixed], ["Incliné de +7°", "Après correction"], h=5)
""")

md(r"""
L'angle est retrouvé à 0,25° près. Ce décalage constant correspond à la légère inclinaison d'origine du scan.
""")

md(r"""
**Conversion PDF → image (150 DPI).** Le fichier `exemple_ticket.pdf` contient un ticket SROIE intégré dans un PDF.
""")

code(r"""
pages = load_document(open("data/samples/exemple_ticket.pdf", "rb").read(), "exemple_ticket.pdf")
print(f"{len(pages)} page(s), taille de la page rendue : {pages[0].shape[1]}×{pages[0].shape[0]} px")
""")

md(r"""
### Quel prétraitement retenir ? Étude comparative

Le prétraitement n'est utile que s'il **améliore réellement l'OCR**. Nous avons mesuré, sur 80 tickets de test, le F1 au
niveau des mots entre la sortie de Tesseract et les transcriptions annotées de SROIE, pour plusieurs configurations
(script `scripts/ablation_preprocessing.py`).
""")

code(r"""
abl = pd.read_csv("data/ablation_preprocessing.csv")
display(abl)
fig, ax = plt.subplots(figsize=(9, 3.4))
y = np.arange(len(abl))[::-1]
kept = abl.index[abl["configuration"].str.startswith("B.")][0]   # configuration retenue
ax.barh(y, abl["f1"], color=[C_ML if i == kept else C_REGEX for i in abl.index], height=0.6)
ax.set_yticks(y); ax.set_yticklabels(abl["configuration"]); ax.set_xlim(0, 0.8)
for yy, v in zip(y, abl["f1"]): ax.text(v + 0.002, yy, f"{v:.3f}", va="center", fontsize=9)
ax.set_xlabel("F1 (mots)"); ax.set_title("Impact du prétraitement sur la qualité OCR (foncé : configuration retenue)"); ax.grid(axis="y", visible=False)
plt.tight_layout(); plt.show()
""")

md(r"""
**Lecture.**
- La **binarisation** (Otsu) dégrade nettement l'OCR (F1 0,70 → 0,64) : Tesseract binarise déjà en interne, de façon
  adaptative, et une binarisation globale efface les caractères pâles des tickets thermiques.
- L'**agrandissement** n'apporte rien et coûte environ 20 % de temps en plus.
- Le **redressement** est neutre ici, car les scans SROIE sont déjà quasiment droits (angles détectés inférieurs à 2°).
  Il devient en revanche **décisif dès que le document est incliné**, comme le montre le test suivant sur 40 tickets
  inclinés artificiellement de 5° (photo prise au téléphone, scan de travers) :
""")

code(r"""
tilt = pd.read_csv("data/ablation_tilt.csv")
display(tilt)
""")

md(r"""
Le redressement fait remonter le F1 de **0,61 à 0,71**, soit le niveau d'un scan droit. Nous retenons donc
**niveaux de gris + redressement, sans binarisation ni agrandissement, `--psm 6`** (bloc de texte uniforme, qui garde
« TOTAL … 9.00 » sur une même ligne).
""")

md(r"""
## 2. Extraction de caractéristiques : Tesseract OCR (CPU)

`pytesseract.image_to_data` renvoie chaque mot avec sa boîte englobante et une confiance. Nous les regroupons
en **lignes** (bloc / paragraphe / ligne). Ce sont ces lignes, et leurs positions, qui alimentent la phase suivante.
""")

code(r"""
o = run_ocr(res.image)
print(f"{len(o.lines)} lignes détectées\n")
print(o.text[:700])
""")

code(r"""
pd.DataFrame([l.to_dict() for l in o.lines]).head(10)
""")

code(r"""
show([draw_boxes(res.image, o)], ["Boîtes des lignes OCR"], h=8)
""")

md(r"""
Le texte est **bruité** : `PERNIAGAAR` au lieu de `PERNIAGAAN`, `1202/2018` au lieu de `12/02/2018`… L'extraction
devra être tolérante. Pour l'ensemble du dataset, ce calcul (0,85 s par ticket en moyenne sur CPU) a été fait une fois par
`scripts/build_ocr_cache.py`.
""")

md(r"""
## 3. Apprentissage / modélisation

### 3.a Approche par règles : expressions régulières

Les règles encodent notre connaissance du domaine :

- **Date** : plusieurs motifs (`jj/mm/aaaa`, `jj-mm-aa`, `jj MMM aaaa`, `aaaa-mm-jj`…) puis une **validation
  calendaire**, ce qui écarte par exemple `45/13/2018`. Les lignes contenant « DATE » sont prioritaires.
- **Total** : montants `\d+[.,]\d{2}` sur les lignes `TOTAL / NETT / AMOUNT DUE / ROUNDED`, en excluant `SUBTOTAL`,
  `QTY`, `DISCOUNT`… La plus haute priorité l'emporte.
- **Entreprise** : la première ligne du haut du ticket contenant un suffixe juridique (`SDN BHD`, `S/B`, `ENTERPRISE`,
  `TRADING`…).
- **Adresse** : les lignes qui suivent, jusqu'à `TEL / GST / INVOICE`.
- **N° de facture** : `INVOICE / RECEIPT / BILL / DOC NO …` suivi d'un identifiant alphanumérique.
""")

code(r"""
for s in ["Date: 25/12/2018 10:31", "DATE 09-01-19", "25 DEC 2018", "Salesperson: Date: 1202/2018", "45/13/2018"]:
    print(f"{s:32s} → {find_dates(s)}")
print()
for s in ["TOTAL (RM) : 112.45", "Total Incl. GST 1,234.50", "RM 9 .00", "QTY 3"]:
    print(f"{s:32s} → {find_amounts(s)}")
""")

code(r"""
regex = RegexExtractor()
pd.DataFrame([regex.extract(o), {**keys["008"], "invoice_no": "—"}], index=["Regex", "Vérité terrain"])
""")

md(r"""
### 3.b Approche par apprentissage : classifieur de motifs textuels

Plutôt que d'écrire toutes les règles, on apprend **le rôle de chaque ligne OCR** : `company`, `address`, `date`,
`total` ou `other`.

**Annotation automatique.** SROIE ne fournit que la valeur des champs, pas l'étiquette de chaque ligne OCR. On aligne
donc chaque ligne sur la vérité terrain par similarité floue (`rapidfuzz.partial_ratio ≥ 85`) pour `company` et `address`,
et par égalité de valeur (date ou montant parsé) pour `date` et `total`.
""")

code(r"""
lab = label_lines(ocrs["008"], keys["008"])
pd.DataFrame({"ligne OCR": [l.text for l in ocrs["008"].lines], "étiquette": lab}).head(16)
""")

md(r"""
**Caractéristiques.** Chaque ligne est décrite par :

- un **TF-IDF de n-grammes de caractères** (2 à 4) sur le texte où les chiffres sont remplacés par `9`. Le modèle
  apprend ainsi des motifs comme `99/99/9999` ou `TOTAL 99.99`, indépendamment des valeurs exactes ;
- **30 caractéristiques de mise en page et de contenu** : position verticale et horizontale relative, largeur, rang de la ligne,
  proportion de chiffres et de lettres, confiance OCR, présence d'un montant, d'une date, de mots-clés (total, suffixe
  d'entreprise, adresse, code postal…), et les mêmes indicateurs pour les **lignes voisines**.

**Modèle.** Une régression logistique (`class_weight="balanced"`, car la classe `other` représente environ 80 % des lignes).
""")

code(r"""
tr_o, tr_k = [ocrs[i] for i in train_ids], [keys[i] for i in train_ids]
te_o, te_k = [ocrs[i] for i in test_ids], [keys[i] for i in test_ids]
model = LineClassifier().fit(tr_o, tr_k)

y_true, y_pred = [], []
for oo, kk in zip(te_o, te_k):
    if not oo.lines: continue
    y_true += label_lines(oo, kk)
    y_pred += list(model.clf.classes_[model.predict_proba_lines(oo).argmax(1)])
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
print(classification_report(y_true, y_pred, digits=3))
""")

code(r"""
fig, ax = plt.subplots(figsize=(5.2, 4.4))
ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=["company", "address", "date", "total", "other"],
                                        normalize="true", values_format=".2f", cmap="Blues", ax=ax, colorbar=False)
ax.set_title("Matrice de confusion (lignes, normalisée par ligne)"); ax.grid(False)
plt.tight_layout(); plt.show()
""")

md(r"""
La classe **`total`** a une précision plus faible. C'est attendu : plusieurs lignes portent le même montant (`TOTAL`,
`CASH`, `ROUNDING`, ligne d'article unique…), et le modèle les confond. Ce n'est pas gênant pour l'extraction, car on retient
le **montant qui cumule le plus de probabilité** sur l'ensemble des lignes (vote pondéré).

**Comparaison de classifieurs** sur les mêmes caractéristiques (F1 macro, niveau ligne) :
""")

code(r"""
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import f1_score
from scipy.sparse import hstack, csr_matrix

def build(ocr_list, key_list):
    T, N, Y = [], [], []
    for oo, kk in zip(ocr_list, key_list):
        if not oo.lines: continue
        t, n = line_features(oo); T += t; N.append(n); Y += label_lines(oo, kk)
    return T, np.vstack(N), Y
Ttr, Ntr, Ytr = build(tr_o, tr_k); Tte, Nte, Yte = build(te_o, te_k)
Xtr = model._matrix(Ttr, Ntr); Xte = model._matrix(Tte, Nte)
cands = {
    "Régression logistique (retenue)": model.clf,
    "SVM linéaire": LinearSVC(C=0.5, class_weight="balanced", random_state=0).fit(Xtr, Ytr),
    "Random Forest (mise en page seule)": RandomForestClassifier(300, class_weight="balanced", n_jobs=-1, random_state=0).fit(Ntr, Ytr),
    "Naive Bayes (TF-IDF seul)": ComplementNB().fit(model.vec.transform(Ttr), Ytr),
}
rows = []
for name, clf in cands.items():
    X = Nte if "Random" in name else (model.vec.transform(Tte) if "Bayes" in name else Xte)
    rows.append({"modèle": name, "F1 macro": round(f1_score(Yte, clf.predict(X), average="macro"), 3)})
pd.DataFrame(rows)
""")

md(r"""
Au niveau des **lignes**, le SVM linéaire et le Random Forest obtiennent un meilleur F1 macro que la régression
logistique. Ce qui compte au final, c'est l'**extraction des champs**. Comparons donc les modèles qui fournissent des
probabilités (le SVM est calibré par validation croisée) :
""")

code(r"""
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
rows = []
for name, clf in {"Régression logistique (retenue)": LogisticRegression(C=4, max_iter=3000, class_weight="balanced"),
                  "SVM linéaire calibré": CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced", max_iter=5000, random_state=0), cv=3)}.items():
    m = LineClassifier(); m.clf = clf; m.fit(tr_o, tr_k)
    sm, _ = evaluate(m, te_o, te_k, test_ids)
    rows.append({"modèle": name, **{f: sm[f]["exact_match"] for f in FIELDS}, "moyenne": sm["mean_exact_match"]})
pd.DataFrame(rows)
""")

md(r"""
Sur le test, le SVM ne devance la régression logistique que de 0,6 point, soit **3 valeurs sur 500**. Or ce jeu de test
nous a servi à repérer des erreurs et à ajuster la méthode (voir plus bas, *Robustesse des résultats*) : il ne suffit pas
pour choisir un modèle. Nous avons donc refait la comparaison par **validation croisée sur les 501 tickets
d'entraînement** (`python scripts/validation_croisee.py --modeles`) :
""")

code(r"""
cv = json.load(open("data/validation_croisee.json", encoding="utf-8"))
(pd.DataFrame(cv["comparaison_modeles"]).T[FIELDS + ["mean"]].astype(float) * 100).round(1).rename(columns={"mean": "moyenne"})
""")

md(r"""
Les deux modèles font **jeu égal**. Nous conservons la **régression logistique**, plus simple à interpréter, plus rapide,
et qui fournit des probabilités nativement, sans recalibrage. Enfin, combiner le texte et la mise en page fait nettement
mieux que le texte seul (F1 macro de 0,77 pour Naive Bayes sur le TF-IDF seul).
""")

md(r"""
## 4. Reconnaissance / inférence et évaluation

Pour un nouveau ticket, on applique : prétraitement → OCR → probabilités par ligne → extraction :

- `company` : la ligne la plus probable, nettoyée (n° d'enregistrement `(123456-X)` retiré) ;
- `address` : le bloc contigu de lignes « address » autour de la plus probable ;
- `date` : la première date valide dans les lignes triées par probabilité ;
- `total` : vote pondéré par P(total).

**Métriques.** On mesure l'**exact match** par champ (date et total comparés en valeur, texte comparé sans tenir compte
des espaces ni de la casse) et une **similarité** caractère (`rapidfuzz.ratio`). Le **plafond OCR** indique la proportion
de tickets où la bonne valeur figure dans le texte de Tesseract. C'est le maximum atteignable en cherchant la valeur
dans ce texte, sans améliorer l'OCR.
""")

code(r"""
s_regex, rows_regex = evaluate(RegexExtractor(), te_o, te_k, test_ids)
s_ml, rows_ml = evaluate(model, te_o, te_k, test_ids)
ceil = {f: np.mean([ocr_ceiling(f, oo, kk.get(f, "")) for oo, kk in zip(te_o, te_k)]) for f in FIELDS}
res_df = pd.DataFrame({
    "Regex · exact": [s_regex[f]["exact_match"] for f in FIELDS],
    "Classifieur · exact": [s_ml[f]["exact_match"] for f in FIELDS],
    "Regex · similarité": [s_regex[f]["similarity"] for f in FIELDS],
    "Classifieur · similarité": [s_ml[f]["similarity"] for f in FIELDS],
    "Plafond OCR": [ceil[f] for f in FIELDS]}, index=FIELDS)
res_df.loc["moyenne"] = res_df.mean()
(res_df * 100).round(1)
""")

code(r"""
fig, ax = plt.subplots(figsize=(10, 4.2))
x = np.arange(len(FIELDS)); w = 0.26
series = [("Regex", [s_regex[f]["exact_match"] for f in FIELDS], C_REGEX),
          ("Classifieur", [s_ml[f]["exact_match"] for f in FIELDS], C_ML),
          ("Plafond OCR", [ceil[f] for f in FIELDS], C_CEIL)]
for k, (name, vals, col) in enumerate(series):
    b = ax.bar(x + (k - 1) * w, np.array(vals) * 100, w - 0.03, color=col, label=name)
    for r, v in zip(b, vals): ax.text(r.get_x() + r.get_width() / 2, v * 100 + 1.2, f"{v*100:.1f}", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(["Entreprise", "Adresse", "Date", "Total"]); ax.set_ylim(0, 100)
ax.set_ylabel("Exact match (%)"); ax.set_title(f"Extraction des champs : jeu de test ({len(test_ids)} tickets)")
ax.legend(frameon=False, ncol=3, loc="upper left"); ax.grid(axis="x", visible=False)
plt.tight_layout(); plt.show()
print(f"Tickets avec les 4 champs corrects : regex {s_regex['all_fields_correct']*100:.1f} % · classifieur {s_ml['all_fields_correct']*100:.1f} %")
""")

md(r"""
### Robustesse des résultats

**Limite du protocole.** Nous avons développé la méthode en observant le jeu de test : le prétraitement a été choisi sur 80 de
ces tickets, et les règles comme les caractéristiques du classifieur ont été ajustées après l'examen d'erreurs de test. Les
scores ci-dessus ne sont donc pas une mesure totalement indépendante. De plus, 125 tickets forment un petit échantillon.

Nous les complétons par une **validation croisée à 5 parts sur les 501 tickets d'entraînement**, dont les erreurs n'ont jamais
servi à ces réglages. Le calcul prend environ 20 secondes (`python scripts/validation_croisee.py`) ; nous rechargeons ici son
résultat.
""")

code(r"""
v = cv["validation_croisee_501"]
noms = {"company": "Entreprise", "address": "Adresse", "date": "Date", "total": "Total", "mean": "Moyenne"}
test = {**{f: (s_regex[f]["exact_match"], s_ml[f]["exact_match"]) for f in FIELDS}, "mean": (s_regex["mean_exact_match"], s_ml["mean_exact_match"])}
cv_df = pd.DataFrame({
    "Regex": {n: v["regex"][f] for f, n in noms.items()},
    "Classifieur": {n: v["ml"][f] for f, n in noms.items()},
    "Écart": {n: v["ml"][f] - v["regex"][f] for f, n in noms.items()},
    "Écart sur le test": {n: test[f][1] - test[f][0] for f, n in noms.items()}})
display((cv_df * 100).round(1))

fig, ax = plt.subplots(figsize=(9, 3.2))
a, b = np.array(v["regex"]["plis"]) * 100, np.array(v["ml"]["plis"]) * 100
y = np.arange(5)[::-1]
ax.hlines(y, a, b, color=C_ML, lw=2, zorder=1)
ax.scatter(a, y, s=70, color=C_REGEX, label="Regex", zorder=2); ax.scatter(b, y, s=70, color=C_ML, label="Classifieur", zorder=2)
ax.set_yticks(y); ax.set_yticklabels([f"Part {i}" for i in range(1, 6)]); ax.set_xlim(49, 61); ax.set_ylim(-0.6, 5.3)
ax.set_xlabel("Exact match moyen (%)"); ax.set_title("Validation croisée : 501 tickets d'entraînement")
ax.legend(frameon=False, ncol=2, loc="upper right"); ax.grid(axis="y", visible=False)
plt.tight_layout(); plt.show()

rep, sd = cv["repetitions"], cv["test_sans_doublons"]
print(f"{len(rep['tirages'])} répartitions différentes : le classifieur l'emporte dans {rep['plis_gagnes_par_ml']} parts, "
      f"avance moyenne de {rep['avance_min']*100:.1f} à {rep['avance_max']*100:.1f} points")
print(f"Sans les {len(sd['retires'])} tickets de test présents en double dans l'entraînement : "
      f"regex {sd['regex']['mean_exact_match']*100:.1f} %, classifieur {sd['ml']['mean_exact_match']*100:.1f} %")
""")

md(r"""
**Lecture.** L'avance du classifieur est confirmée, mais elle est réduite de moitié : environ **3 points** au lieu de 6. Le gain
sur l'**adresse** est solide. Celui sur le **total**, visible sur le jeu de test, ne se confirme pas : les deux méthodes
s'y valent. Les tickets en double ont un effet négligeable.
""")

md(r"""
### Analyse des erreurs
""")

code(r"""
err = pd.DataFrame(rows_ml)
for f in ["company", "total", "date"]:
    print(f"── {f} : exemples d'erreurs du classifieur")
    display(err.loc[err[f + "_ok"] == 0, ["id", f + "_pred", f + "_gt"]].head(6))
""")

md(r"""
L'essentiel des erreurs restantes vient de l'**OCR**, pas de l'extraction : lettres confondues (`PERNIAGAAR`, `TKANO`),
séparateurs perdus dans les dates, chiffres mal lus dans les montants (`112.46` au lieu de `112.45`). Pour la date, le
classifieur atteint déjà le plafond OCR (80,8 % pour 81,6 %). L'écart le plus grand concerne l'**adresse** : elle s'étend sur
plusieurs lignes, et une seule erreur de caractère suffit à faire échouer l'exact match, alors que la similarité dépasse 90 %.
""")

md(r"""
### Inférence de bout en bout sur un PDF

C'est exactement ce qu'appelle l'API (`POST /api/extract`).
""")

code(r"""
import joblib; joblib.dump(model, "models/line_classifier.joblib")
out = process_document(open("data/samples/exemple_ticket.pdf", "rb").read(), "exemple_ticket.pdf", method="ml")
print(json.dumps(out["fields"], indent=2, ensure_ascii=False))
print("Temps total :", out["total_ms"], "ms")
""")

md(r"""
## Conclusion

| | Regex | Classifieur |
|---|---|---|
| Apprentissage | aucun | 501 tickets annotés |
| Explicabilité | totale | bonne (poids, probabilités) |
| Exact match moyen, test | 49,6 % | **55,6 %** |
| Exact match moyen, validation croisée | 53,7 % | **56,8 %** |
| Robustesse au bruit OCR | faible | meilleure |

1. Un prétraitement **léger** est préférable : binariser dégrade Tesseract, agrandir n'apporte rien. Le redressement est sans effet sur des scans droits, mais il récupère 10 points de F1 sur des documents inclinés.
2. Le **classifieur de lignes** dépasse les règles écrites à la main d'environ 3 points en validation croisée, surtout grâce à l'adresse (+8,6 points), car il combine le texte et la position. Sur le total, les deux méthodes se valent.
3. Le **goulot d'étranglement est l'OCR** : le plafond de 34 % sur l'adresse et de 53 % sur l'entreprise limite toute méthode d'extraction.

**Pistes d'amélioration.** Un OCR plus robuste (PaddleOCR, docTR), une correction lexicale des noms d'entreprises connus, ou un
modèle de compréhension de document (LayoutLMv3, Donut), qui exploitent ensemble le texte, la position et l'image.
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebook.ipynb")
print("ok", len(C), "cellules")
