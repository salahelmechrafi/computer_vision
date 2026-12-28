# OCR-Based Information Extraction from Images and PDFs

**Sujet 4, Vision par ordinateur (EMSI · 5IIR).** Ce projet extrait automatiquement **l'entreprise, l'adresse, la date, le total
et le numéro de facture** d'un ticket de caisse ou d'une facture (image ou PDF), sur le jeu de données **SROIE** (ICDAR 2019).

```
Document (image / PDF)
   │  1. Prétraitement   PDF → image 150 DPI · niveaux de gris · correction de l'inclinaison
   │  2. OCR             Tesseract (CPU) → lignes de texte + boîtes + confiance
   │  3. Modélisation    Regex  |  classifieur de lignes (TF-IDF + mise en page → régression logistique)
   ▼  4. Reconnaissance  champs structurés → JSON / CSV
```

## Résultats (jeu de test : 125 tickets)

| Champ | Regex | Classifieur | Plafond OCR* |
|---|---|---|---|
| Entreprise | 35,2 % | **41,6 %** | 52,8 % |
| Adresse | 16,8 % (sim. 75 %) | **27,2 %** (sim. 90 %) | 34,4 % |
| Date | 80,8 % | 80,8 % | 81,6 % |
| Total | 65,6 % | **72,8 %** | 88,0 % |
| **Moyenne** | 49,6 % | **55,6 %** | |

\* proportion de tickets où la bonne valeur apparaît dans le texte de Tesseract, c'est-à-dire le maximum atteignable sans changer d'OCR.

**Validation croisée** (501 tickets d'entraînement) : Regex 53,7 %, classifieur **56,8 %**. L'avance est donc d'environ
3 points ; elle est solide sur l'adresse et ne se confirme pas sur le total. Détails dans `rapport/Rapport_OCR_SROIE.pdf`.

---

## Installation (Windows + VS Code)

### 1. Installer Tesseract (une seule fois)

1. Télécharger l'installateur Windows de **Tesseract 5** (build UB Mannheim) :
   <https://github.com/UB-Mannheim/tesseract/wiki>
2. L'installer dans le dossier par défaut `C:\Program Files\Tesseract-OCR\`. Le code le trouve automatiquement.
   Si vous l'installez ailleurs, définissez la variable d'environnement `TESSERACT_CMD` avec le chemin de `tesseract.exe`.
3. Vérifier : `& "C:\Program Files\Tesseract-OCR\tesseract.exe" --version`

### 2. Ouvrir le projet dans VS Code

`Fichier → Ouvrir le dossier… → Bureau\ocr-receipts`, puis ouvrir un terminal (`Ctrl + ù`) :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # si bloqué : Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
```

Dans VS Code, choisir l'interpréteur `.venv` (`Ctrl + Shift + P` → *Python: Select Interpreter*).

### 3. Lancer l'application web

```powershell
uvicorn api.main:app --reload
```

Pour lancer avec **F5**, choisissez **« API FastAPI (uvicorn) »** dans VS Code. Ouvrez ensuite :

- **http://localhost:8000** : l'interface (dépôt de fichier, étapes, champs, comparaison Regex/ML, export, onglet *Évaluation*)
- **http://localhost:8000/docs** : la documentation interactive de l'API (Swagger)

### 4. Le notebook

Ouvrez `notebook.ipynb` dans VS Code, sélectionnez le noyau `.venv`, puis cliquez sur *Run All*. Il présente les 4 phases,
l'étude du prétraitement, l'entraînement, l'évaluation et l'analyse des erreurs.

### En ligne de commande

```powershell
python -m ocr_pipeline.pipeline data\samples\exemple_ticket.pdf --method ml
python -m ocr_pipeline.pipeline data\samples\005.jpg --method regex
```

---

## API

| Méthode | Route | Description |
|---|---|---|
| `POST` | `/api/extract?method=ml\|regex&images=true` | fichier (`multipart/form-data`, champ `file`) → JSON |
| `GET` | `/api/metrics` | scores sur le jeu de test |
| `GET` | `/api/samples` | tickets d'exemple + vérité terrain |
| `GET` | `/api/health` | version de Tesseract, état du modèle |

Exemple de réponse (`fields`) :

```json
{ "company": "BOOK TA -K (TAMAN DAYA) SDN BHD", "address": "…81100 JOHOR BAHRU, JOHOR",
  "date": "25/12/2018", "date_iso": "2018-12-25", "total": "9.00", "invoice_no": "TD01167104" }
```

## Structure

```
ocr-receipts/
├── ocr_pipeline/
│   ├── preprocessing.py   phase 1 : PDF→image 150 DPI, gris, deskew (profil de projection), binarisation
│   ├── ocr.py             phase 2 : Tesseract → lignes (texte, boîte, confiance)
│   ├── extractors.py      phases 3-4 : RegexExtractor, LineClassifier, métriques
│   └── pipeline.py        bout en bout (utilisé par l'API, le notebook et la ligne de commande)
├── api/main.py            FastAPI
├── web/                   index.html, style.css, app.js (sans framework)
├── .vscode/               configurations F5
├── lancer.bat             démarre l'application sous Windows (double-clic)
├── rapport/               rapport PDF + sources LaTeX
├── presentation/          diapositives de la soutenance (PDF)
├── models/line_classifier.joblib
├── data/
│   ├── ocr_cache.json.gz          texte OCR pré-calculé des 626 tickets
│   ├── sroie_keys.json            vérité terrain SROIE
│   ├── split.json                 découpage train/test (graine 42)
│   ├── metrics.json, predictions_test.csv
│   ├── ablation_preprocessing.csv, ablation_tilt.csv
│   └── samples/                   8 tickets de test + 1 PDF d'exemple
├── scripts/
│   ├── build_ocr_cache.py         relance l'OCR sur tout SROIE
│   ├── train_eval.py              entraîne le classifieur + évalue Regex/ML
│   ├── ablation_preprocessing.py  compare les prétraitements
│   ├── ablation_tilt.py           robustesse à l'inclinaison
│   ├── validation_croisee.py      validation croisée et doublons
│   └── piste_controle_total.py    piste : reçu - rendu = total
└── notebook.ipynb
```

## Ré-entraîner / tout recalculer

```powershell
python scripts\train_eval.py      # ré-entraîne à partir de data\ocr_cache.json.gz (quelques secondes)
```

Si le modèle `.joblib` ne se charge pas (version de scikit-learn différente), l'API et le pipeline le **ré-entraînent
automatiquement** au démarrage.

Pour relancer l'OCR sur les images, téléchargez SROIE ([Kaggle](https://www.kaggle.com/datasets/tatevikhakobyan/sroie-datasetv1)
ou [GitHub, données corrigées](https://github.com/zzzDavid/ICDAR-2019-SROIE/tree/master/data)) avec les dossiers `img/`, `key/` et `box/`, puis :

```powershell
python scripts\build_ocr_cache.py <SROIE>\img data\ocr_cache          # environ 7 min sur CPU
python scripts\train_eval.py --cache data\ocr_cache --keys <SROIE>\key
python scripts\ablation_preprocessing.py <SROIE> 80
```

## Données

626 tickets annotés de SROIE (version corrigée du dépôt *zzzDavid/ICDAR-2019-SROIE*), découpés en 501 pour
l'entraînement et 125 pour le test. Pour comparer les dates, on compare les valeurs calendaires ; pour les totaux,
les valeurs numériques ; pour le texte, on ignore la casse et les espaces.
