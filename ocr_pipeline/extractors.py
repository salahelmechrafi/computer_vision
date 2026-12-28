"""
Phases 3 & 4 — Modélisation et reconnaissance des champs
=========================================================
Deux approches, comparées dans le notebook :

1. RegexExtractor   : règles écrites à la main (expressions régulières + heuristiques
                      de position). Aucun apprentissage.
2. LineClassifier   : un classifieur de motifs textuels (régression logistique) qui
                      apprend, à partir des tickets annotés, le rôle de chaque ligne OCR
                      (company / address / date / total / other). Les valeurs sont ensuite
                      extraites des lignes les plus probables avec les mêmes parseurs.

Champs : company, address, date, total (+ invoice_no, non annoté dans SROIE).
"""
from __future__ import annotations

import re
from datetime import date as _date

import numpy as np
from rapidfuzz import fuzz

from .ocr import OcrLine, OcrResult

FIELDS = ["company", "address", "date", "total"]
LABELS = ["other"] + FIELDS


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #
def norm(s: str) -> str:
    s = (s or "").upper()
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def norm_compact(s: str) -> str:
    """Pour la comparaison : majuscules, sans espaces."""
    return re.sub(r"\s+", "", (s or "").upper())


# --------------------------------------------------------------------------- #
# Dates
# --------------------------------------------------------------------------- #
MONTHS = {"JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6, "JUL": 7,
          "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12}
_MON = r"(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*"
DATE_PATTERNS = [
    # 25/12/2018  25-12-18  25.12.2018
    (re.compile(r"(?<!\d)(\d{1,2})\s?([/\-.])\s?(\d{1,2})\s?\2\s?(\d{4}|\d{2})(?!\d)"), "dmy"),
    # 12022018 / 1202/2018 (séparateur perdu par l'OCR) — uniquement si précédé de DATE
    (re.compile(r"DATE\s*:?\s*(\d{2})(\d{2})[/\-.]?(\d{4})(?!\d)"), "dmy_nosep"),
    # 2018-12-25
    (re.compile(r"(?<!\d)(\d{4})([/\-.])(\d{1,2})\2(\d{1,2})(?!\d)"), "ymd"),
    # 25 DEC 2018  25-Dec-18  25/DEC/2018
    (re.compile(r"(?<!\d)(\d{1,2})\s?[\-/ ]?\s?" + _MON + r"\s?[\-/ ,]?\s?(\d{4}|\d{2})(?!\d)", re.I), "dMy"),
    # DEC 25, 2018
    (re.compile(_MON + r"\s(\d{1,2}),?\s(\d{4})(?!\d)", re.I), "Mdy"),
]


def _valid(d: int, m: int, y: int) -> _date | None:
    if y < 100:
        y += 2000
    if not (1990 <= y <= 2035):
        return None
    try:
        return _date(y, m, d)
    except ValueError:
        return None


def find_dates(text: str) -> list[tuple[str, _date]]:
    """Toutes les dates valides d'un texte : (chaîne trouvée, date)."""
    out = []
    t = text.upper()
    for rx, kind in DATE_PATTERNS:
        for m in rx.finditer(t):
            g = m.groups()
            if kind == "dmy_nosep":
                d = _valid(int(g[0]), int(g[1]), int(g[2]))
                if d:
                    out.append((f"{g[0]}/{g[1]}/{g[2]}", d))
                continue
            if kind == "dmy":
                d = _valid(int(g[0]), int(g[2]), int(g[3]))
            elif kind == "ymd":
                d = _valid(int(g[3]), int(g[2]), int(g[0]))
            elif kind == "dMy":
                d = _valid(int(g[0]), MONTHS[g[1][:3]], int(g[2]))
            else:
                d = _valid(int(g[1]), MONTHS[g[0][:3]], int(g[2]))
            if d:
                out.append((m.group(0).strip(), d))
    return out


def parse_date(s: str) -> _date | None:
    r = find_dates(s or "")
    return r[0][1] if r else None


# --------------------------------------------------------------------------- #
# Montants
# --------------------------------------------------------------------------- #
AMOUNT_RE = re.compile(r"(?<![\d.,])(\d{1,3}(?:,\d{3})+|\d+)\s?[.,]\s?(\d{2})(?![\d%])")


def find_amounts(text: str) -> list[float]:
    vals = []
    for m in AMOUNT_RE.finditer(text):
        try:
            vals.append(float(m.group(1).replace(",", "") + "." + m.group(2)))
        except ValueError:
            pass
    return vals


def parse_amount(s: str) -> float | None:
    v = find_amounts((s or "").replace("$", " ").replace("RM", " "))
    return v[-1] if v else None


def fmt_amount(v: float | None) -> str:
    return "" if v is None else f"{v:.2f}"


# --------------------------------------------------------------------------- #
# Lexiques
# --------------------------------------------------------------------------- #
TOTAL_KW = re.compile(r"\b(GRAND\s*TOTAL|TOTAL|NETT|NET\s*AMT|AMOUNT\s*DUE|AMT\s*DUE|ROUND(ED|ING)?\s*TOTAL|TOTAL\s*PAYABLE|BALANCE\s*DUE)\b")
TOTAL_EXCL = re.compile(r"\b(SUB\s*-?\s*TOTAL|SUBTOTAL|QTY|QUANTITY|ITEM|ITEMS|DISC|DISCOUNT|SAVING|TAX\s*CODE|EXCL|EXCLUSIVE|GST\s*SUMMARY)\b")
CASH_KW = re.compile(r"\b(CASH|CHANGE|TENDER|PAID|CARD|VISA|MASTER)\b")
COMPANY_KW = re.compile(r"\b(SDN\.?\s*BHD\.?|S/B|BHD\.?|ENTERPRISE|TRADING|RESTAURANT|RESTORAN|MART|STORE|SHOP|"
                        r"HARDWARE|STATIONERY|PERNIAGAAN|KEDAI|SUPERMARKET|BOOKSTORE|BAKERY|CAFE|MARKETING|"
                        r"HOLDINGS|COMPANY|CO\.|INDUSTRIES|PHARMACY|FARMASI|EMPORIUM|GIFT|ELECTRICAL|MACHINERY|"
                        r"MINI\s*MARKET|FOOD|SERVICES|CORPORATION|LTD)\b")
ADDRESS_KW = re.compile(r"\b(JALAN|JLN|TAMAN|TMN|LORONG|LOT|NO\.?|BLOK|BLOCK|BANDAR|KAMPUNG|KG|PERSIARAN|"
                        r"JOHOR|SELANGOR|KUALA|LUMPUR|PUCHONG|SHAH\s*ALAM|PETALING|JAYA|KLANG|SUBANG|"
                        r"CHERAS|SEREMBAN|MELAKA|PENANG|PULAU|PINANG|PAHANG|PERAK|KEDAH|NEGERI|SEMBILAN|"
                        r"WILAYAH|PERSEKUTUAN|SEKSYEN|SECTION|INDUSTRIAL|PARK|PLAZA|MALL|FLOOR|ROAD|STREET|"
                        r"AVENUE|BATU|BAHRU|SG|SUNGAI|KAJANG|SEMENYIH|RAWANG|AMPANG|KEPONG|SRI|SERI|UTAMA|"
                        r"MALAYSIA)\b")
POSTCODE_RE = re.compile(r"(?<!\d)\d{5}(?!\d)")
STOP_ADDRESS = re.compile(r"\b(TEL|PHONE|FAX|GST|REG|INVOICE|RECEIPT|DATE|CO\.?\s*NO|COMPANY\s*NO|"
                          r"CASHIER|TAX|EMAIL|WEBSITE|WWW|H/P|HP|DOC|BILL|TABLE)\b")
NOT_COMPANY = re.compile(r"\b(TAX\s*INVOICE|INVOICE|RECEIPT|WELCOME|CASH\s*BILL|SIMPLIFIED|OFFICIAL)\b")
INVOICE_RE = re.compile(
    r"\b(?:TAX\s*)?(?:INVOICE|INV|RECEIPT|RCPT|BILL|DOC(?:UMENT)?|CHECK|CHK|ORDER|SLIP|TRANS(?:ACTION)?|CS|REF)"
    r"\s*(?:NO|NUM|NUMBER|#|ID)?\s*[.:;#]*\s*[:;#]?\s*([A-Z]{0,4}[\-/]?\d[\dA-Z\-/]{2,})")


REG_NO_RE = re.compile(r"\(?\s*(CO\.?\s*)?(REG\.?\s*)?(NO\.?)?\s*:?\s*\d{4,}\s*-?\s*[A-Z0-9¥]?\s*\)?\s*$")


def clean_company(t: str) -> str:
    """Retire le bruit autour de la raison sociale : ponctuation initiale, n° d'enregistrement."""
    t = norm(t)
    if ":" in t and re.search(r"DIMILIKI|OWNED BY|COMPANY", t.split(":")[0]):
        t = t.split(":", 1)[1]
    t = REG_NO_RE.sub("", t)
    t = re.sub(r"^[^A-Z0-9(]+", "", t)
    t = re.sub(r"[^A-Z0-9).]+$", "", t)
    return t.strip()


def find_invoice_no(lines: list[str]) -> str:
    for t in lines:
        m = INVOICE_RE.search(norm(t))
        if m:
            return m.group(1).strip("-/")
    return ""


# --------------------------------------------------------------------------- #
# 1) Extracteur à base de règles
# --------------------------------------------------------------------------- #
class RegexExtractor:
    name = "regex"

    def extract(self, ocr: OcrResult) -> dict:
        lines = [norm(l.text) for l in ocr.lines]
        comp_idx, company = self._company(lines)
        return {
            "company": clean_company(company),
            "address": self._address(lines, comp_idx),
            "date": self._date(lines),
            "total": fmt_amount(self._total(lines)),
            "invoice_no": find_invoice_no(lines),
        }

    # --- company : première ligne « raison sociale » en haut du ticket
    def _company(self, lines):
        top = lines[: max(8, len(lines) // 3)]
        for i, t in enumerate(top):
            if COMPANY_KW.search(t) and not NOT_COMPANY.search(t):
                return i, t
        for i, t in enumerate(top):
            letters = sum(c.isalpha() for c in t)
            if letters >= 4 and letters / max(len(t), 1) > 0.6 and not NOT_COMPANY.search(t):
                return i, t
        return -1, ""

    # --- address : lignes qui suivent la raison sociale, jusqu'au téléphone/GST
    def _address(self, lines, start):
        out = []
        for t in lines[start + 1: start + 8]:
            if STOP_ADDRESS.search(t) and out:
                break
            if re.fullmatch(r"\(?\s*(CO\.?\s*)?(REG\.?\s*)?(NO\.?)?\s*:?\s*\d{4,}[\-\s]?[A-Z]\s*\)?", t):
                continue  # numéro d'enregistrement « (123456-X) »
            if ADDRESS_KW.search(t) or POSTCODE_RE.search(t) or (out and len(t) > 6):
                if STOP_ADDRESS.search(t):
                    break
                out.append(t)
            elif out:
                break
        return " ".join(out)

    # --- date : priorité aux lignes contenant le mot DATE
    def _date(self, lines):
        ordered = [t for t in lines if "DATE" in t] + lines
        for t in ordered:
            d = find_dates(t)
            if d:
                return d[0][0]
        return ""

    # --- total : montants sur les lignes « TOTAL », hors sous-total/quantité
    def _total(self, lines):
        cands = []
        for i, t in enumerate(lines):
            if TOTAL_KW.search(t) and not TOTAL_EXCL.search(t):
                amts = find_amounts(t)
                if not amts and i + 1 < len(lines):
                    amts = find_amounts(lines[i + 1])
                if amts:
                    prio = 2 if re.search(r"GRAND|ROUND|NETT|PAYABLE|DUE|INCL", t) else 1
                    cands.append((prio, amts[-1]))
        if cands:
            best = max(c[0] for c in cands)
            return max(v for p, v in cands if p == best)
        # repli : le plus grand montant inférieur ou égal au montant payé en espèces
        amts = [a for t in lines if not CASH_KW.search(t) for a in find_amounts(t)]
        return max(amts) if amts else None


# --------------------------------------------------------------------------- #
# 2) Classifieur de lignes
# --------------------------------------------------------------------------- #
def _shape(t: str) -> str:
    """Remplace les chiffres par 9 pour que le modèle généralise sur les montants/dates."""
    return re.sub(r"\d", "9", norm(t))


def line_features(ocr: OcrResult) -> tuple[list[str], np.ndarray]:
    """Texte (pour TF-IDF) + caractéristiques numériques de chaque ligne."""
    lines = ocr.lines
    n = len(lines)
    H = max(ocr.height, 1)
    W = max(ocr.width, 1)
    texts, num = [], []
    flags = []
    for l in lines:
        t = norm(l.text)
        flags.append([bool(TOTAL_KW.search(t)) and not TOTAL_EXCL.search(t),
                      bool(find_dates(t)), bool(COMPANY_KW.search(t)), bool(ADDRESS_KW.search(t))])
    for k, l in enumerate(lines):
        t = norm(l.text)
        L = max(len(t), 1)
        amts = find_amounts(t)
        prev_f = flags[k - 1] if k > 0 else [False] * 4
        next_f = flags[k + 1] if k + 1 < n else [False] * 4
        texts.append(_shape(t))
        num.append([
            l.y / H, (l.y + l.h) / H, l.x / W, (l.x + l.w) / W, l.w / W,
            k / max(n - 1, 1), min(k, 15) / 15,
            sum(c.isdigit() for c in t) / L, sum(c.isalpha() for c in t) / L,
            min(L, 80) / 80, l.conf / 100,
            float(bool(amts)), float(len(amts)), *map(float, flags[k]),
            float(bool(TOTAL_EXCL.search(t))), float(bool(CASH_KW.search(t))),
            float(bool(POSTCODE_RE.search(t))), float(bool(STOP_ADDRESS.search(t))),
            float(bool(NOT_COMPANY.search(t))),
            *map(float, prev_f), *map(float, next_f),
        ])
    return texts, np.asarray(num, dtype=np.float32).reshape(n, -1)


def label_lines(ocr: OcrResult, key: dict) -> list[str]:
    """Annotation automatique des lignes OCR à partir de la vérité terrain SROIE."""
    comp = norm(key.get("company", ""))
    addr = norm(key.get("address", ""))
    gdate = parse_date(key.get("date", ""))
    gtotal = parse_amount(key.get("total", ""))
    # pour le total : on privilégie les lignes « TOTAL / NETT / DUE … » qui portent le bon montant
    def has_total(t):
        return gtotal is not None and any(abs(a - gtotal) < 1e-6 for a in find_amounts(t))
    kw_total = [bool(TOTAL_KW.search(norm(l.text))) and not TOTAL_EXCL.search(norm(l.text))
                and has_total(norm(l.text)) for l in ocr.lines]
    strict_total = any(kw_total)
    labels = []
    for k, l in enumerate(ocr.lines):
        t = norm(l.text)
        lab = "other"
        if len(t) >= 3:
            if comp and len(t) >= 4 and fuzz.partial_ratio(t, comp) >= 85 and len(t) <= len(comp) * 1.3 + 3:
                lab = "company"
            elif addr and len(t) >= 6 and fuzz.partial_ratio(t, addr) >= 85 and len(t) <= len(addr) + 5:
                lab = "address"
            elif gdate and any(d == gdate for _, d in find_dates(t)):
                lab = "date"
            elif (kw_total[k] if strict_total else has_total(t)):
                lab = "total"
        labels.append(lab)
    return labels


class LineClassifier:
    """TF-IDF (n-grammes de caractères) + caractéristiques de mise en page → régression logistique."""
    name = "ml"

    def __init__(self, C: float = 4.0):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2,
                                   sublinear_tf=True, max_features=30000)
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")

    # --- apprentissage
    def _matrix(self, texts, num, fit=False):
        from scipy.sparse import hstack, csr_matrix
        if fit:
            T = self.vec.fit_transform(texts)
            N = self.scaler.fit_transform(num)
        else:
            T = self.vec.transform(texts)
            N = self.scaler.transform(num)
        return hstack([T, csr_matrix(N)]).tocsr()

    def fit(self, ocrs: list[OcrResult], keys: list[dict]):
        texts, nums, ys = [], [], []
        for o, k in zip(ocrs, keys):
            if not o.lines:
                continue
            t, n = line_features(o)
            texts += t; nums.append(n); ys += label_lines(o, k)
        X = self._matrix(texts, np.vstack(nums), fit=True)
        self.clf.fit(X, ys)
        return self

    def predict_proba_lines(self, ocr: OcrResult) -> np.ndarray:
        if not ocr.lines:
            return np.zeros((0, len(self.clf.classes_)))
        t, n = line_features(ocr)
        return self.clf.predict_proba(self._matrix(t, n))

    # --- inférence
    def extract(self, ocr: OcrResult) -> dict:
        lines = [norm(l.text) for l in ocr.lines]
        res = {"company": "", "address": "", "date": "", "total": "",
               "invoice_no": find_invoice_no(lines)}
        if not lines:
            return res
        P = self.predict_proba_lines(ocr)
        cls = list(self.clf.classes_)
        col = {c: cls.index(c) for c in cls}
        pred = P.argmax(1)

        # company : ligne la plus probable (+ ligne voisine si elle est aussi « company »)
        pc = P[:, col["company"]]
        i = int(pc.argmax())
        parts = [i]
        for j in (i - 1, i + 1):
            if 0 <= j < len(lines) and cls[pred[j]] == "company" and pc[j] > 0.5:
                parts.append(j)
        res["company"] = clean_company(" ".join(lines[j] for j in sorted(parts)))

        # address : bloc contigu de lignes « address » autour de la plus probable
        pa = P[:, col["address"]]
        i = int(pa.argmax())
        if pa[i] > 0.3:
            is_addr = [cls[pred[j]] == "address" or pa[j] > 0.35 for j in range(len(lines))]
            lo = hi = i
            # on étend le bloc en tolérant une ligne « trou » (ligne mal lue par l'OCR)
            while lo - 1 >= 0 and (is_addr[lo - 1] or (lo - 2 >= 0 and is_addr[lo - 2] and pa[lo - 1] > 0.1)):
                lo -= 1
            while hi + 1 < len(lines) and (is_addr[hi + 1] or (hi + 2 < len(lines) and is_addr[hi + 2] and pa[hi + 1] > 0.1)):
                hi += 1
            res["address"] = " ".join(lines[j] for j in range(lo, hi + 1) if is_addr[j])

        # date / total : on parcourt les lignes par probabilité décroissante
        for j in np.argsort(-P[:, col["date"]]):
            d = find_dates(lines[j])
            if d:
                res["date"] = d[0][0]
                break
        # vote : chaque montant reçoit la somme des P(total) des lignes où il apparaît
        votes: dict[float, float] = {}
        for j, t in enumerate(lines):
            a = find_amounts(t)
            if a:
                votes[a[-1]] = votes.get(a[-1], 0.0) + float(P[j, col["total"]])
        if votes:
            res["total"] = fmt_amount(max(votes, key=votes.get))
        return res


# --------------------------------------------------------------------------- #
# Évaluation
# --------------------------------------------------------------------------- #
def field_match(field: str, pred: str, gt: str) -> bool:
    if field == "date":
        a, b = parse_date(pred), parse_date(gt)
        return a is not None and a == b
    if field == "total":
        a, b = parse_amount(pred), parse_amount(gt)
        return a is not None and b is not None and abs(a - b) < 1e-6
    return norm_compact(pred) == norm_compact(gt) and bool(gt)


def field_similarity(pred: str, gt: str) -> float:
    return fuzz.ratio(norm(pred), norm(gt)) / 100


def ocr_ceiling(field: str, ocr: OcrResult, gt: str) -> bool:
    """La bonne valeur est-elle seulement présente dans le texte OCR ? (borne supérieure)"""
    text = ocr.text
    if field == "date":
        g = parse_date(gt)
        return g is not None and any(d == g for _, d in find_dates(text))
    if field == "total":
        g = parse_amount(gt)
        return g is not None and any(abs(a - g) < 1e-6 for a in find_amounts(text))
    return bool(gt) and norm_compact(gt) in norm_compact(text)
