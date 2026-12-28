// ------------------------------------------------------------------
// OCR Receipts — interface web (JavaScript sans framework)
// ------------------------------------------------------------------
const $ = (s) => document.querySelector(s);
const FIELDS = ["company", "address", "date", "total", "invoice_no"];
const LABELS = { company: "Entreprise", address: "Adresse", date: "Date", total: "Total",
                 invoice_no: "N° facture" };
const STEP_NAMES = { original: "Original", gris: "Niveaux de gris", redressee: "Redressée",
                     binarisee: "Binarisée", boites_ocr: "Boîtes OCR" };
const HINTS = {
  ml: "Régression logistique sur les lignes OCR (TF-IDF + mise en page).",
  regex: "Expressions régulières + heuristiques de position, sans apprentissage.",
};

let method = "ml";
let lastFile = null;      // { blob, name, gt }
let lastResult = null;

// ---------------- navigation
document.querySelectorAll(".tab-main").forEach((b) => b.onclick = () => {
  document.querySelectorAll(".tab-main").forEach((x) => x.classList.toggle("active", x === b));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === "view-" + b.dataset.view));
  if (b.dataset.view === "metrics") loadMetrics();
});

// ---------------- statut
fetch("/api/health").then((r) => r.json()).then((h) => {
  const s = $("#status");
  const ok = h.tesseract !== "introuvable" && h.model_loaded;
  s.textContent = ok ? `Tesseract ${h.tesseract} · modèle chargé`
                     : (h.tesseract === "introuvable" ? "Tesseract introuvable" : "Modèle absent");
  s.className = "chip " + (ok ? "ok" : "ko");
}).catch(() => { $("#status").textContent = "API hors ligne"; $("#status").className = "chip ko"; });

// ---------------- méthode
document.querySelectorAll("#method button").forEach((b) => b.onclick = () => {
  method = b.dataset.m;
  document.querySelectorAll("#method button").forEach((x) => x.classList.toggle("active", x === b));
  $("#method-hint").textContent = HINTS[method];
  if (lastFile) run(lastFile);
});

// ---------------- dépôt de fichier
const drop = $("#drop");
$("#file").onchange = (e) => e.target.files[0] && run({ blob: e.target.files[0], name: e.target.files[0].name });
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) run({ blob: f, name: f.name }); });

// ---------------- exemples
fetch("/api/samples").then((r) => r.json()).then((list) => {
  const box = $("#samples");
  list.forEach((s) => {
    const b = document.createElement("button");
    b.className = "sample";
    const isPdf = s.name.toLowerCase().endsWith(".pdf");
    b.innerHTML = (isPdf ? `<div class="pdf">PDF</div>` : `<img src="${s.url}" loading="lazy" alt="">`) +
                  `<span>${s.name}</span>`;
    b.onclick = async () => {
      const blob = await (await fetch(s.url)).blob();
      run({ blob, name: s.name, gt: s.ground_truth });
    };
    box.appendChild(b);
  });
});

// ---------------- étapes
function steps(state, timings) {
  const order = ["pre", "ocr", "ext", "json"];
  document.querySelectorAll("#stepper li").forEach((li) => {
    li.classList.remove("run", "done");
    li.querySelector("em").textContent = "";
    if (state === "run") li.classList.add("run");
    if (state === "done") li.classList.add("done");
  });
  if (timings) {
    const t = { pre: timings.preprocess, ocr: timings.ocr, ext: timings.extraction };
    order.forEach((k) => { if (t[k] !== undefined) $(`#stepper li[data-s=${k}] em`).textContent = t[k] + " ms"; });
    $("#stepper li[data-s=json] em").textContent = "JSON / CSV";
  }
}

// ---------------- appel API
async function run(file) {
  lastFile = file;
  $("#empty").classList.add("hidden");
  $("#error").classList.add("hidden");
  $("#out").classList.add("hidden");
  $("#loading").classList.remove("hidden");
  steps("run");
  const fd = new FormData();
  fd.append("file", file.blob, file.name);
  try {
    const r = await fetch(`/api/extract?method=${method}&images=true`, { method: "POST", body: fd });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || r.statusText);
    lastResult = data;
    render(data, file.gt);
  } catch (e) {
    steps();
    $("#error").textContent = "Erreur : " + e.message;
    $("#error").classList.remove("hidden");
  } finally {
    $("#loading").classList.add("hidden");
  }
}

// ---------------- comparaison avec la vérité terrain (même logique que l'évaluation)
const compact = (s) => (s || "").toUpperCase().replace(/\s+/g, "");
const amount = (s) => { const m = (s || "").replace(/[$RM]/g, "").match(/(\d[\d,]*)[.,](\d{2})/g);
  return m ? parseFloat(m[m.length - 1].replace(/,(?=\d{3})/g, "").replace(",", ".")) : null; };
function match(field, pred, gt) {
  if (!gt) return null;
  if (field === "total") return amount(pred) !== null && amount(pred) === amount(gt);
  if (field === "date") return compact(pred).replace(/[^0-9A-Z]/g, "") === compact(gt).replace(/[^0-9A-Z]/g, "");
  return compact(pred) === compact(gt);
}

function esc(s) { return String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

// ---------------- rendu
function render(d, gt) {
  const page = d.pages[0];
  steps("done", page.timings_ms);
  $("#out").classList.remove("hidden");

  // images
  const tabs = $("#img-tabs"); tabs.innerHTML = "";
  const keys = Object.keys(page.images || {});
  const show = (k) => {
    $("#img-view").src = page.images[k];
    tabs.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.k === k));
    $("#legend").style.visibility = k === "boites_ocr" ? "visible" : "hidden";
  };
  keys.forEach((k) => {
    const b = document.createElement("button");
    b.textContent = STEP_NAMES[k] || k; b.dataset.k = k; b.onclick = () => show(k);
    tabs.appendChild(b);
  });
  if (keys.length) show(keys.includes("boites_ocr") ? "boites_ocr" : keys[0]);
  $("#angle").textContent = `Inclinaison corrigée : ${page.angle}°` + (d.n_pages > 1 ? ` · ${d.n_pages} pages` : "");

  // champs
  const f = d.fields;
  let ok = 0, n = 0;
  $("#fields").innerHTML = FIELDS.map((k) => {
    const m = gt ? match(k, f[k], gt[k]) : null;
    if (m !== null) { n++; if (m) ok++; }
    const badge = m === null ? "" : `<span class="badge ${m ? "ok" : "ko"}">${m ? "✓ correct" : "✗ différent"}</span>`;
    const input = k === "address"
      ? `<textarea data-k="${k}" rows="2">${esc(f[k])}</textarea>`
      : `<input data-k="${k}" value="${esc(f[k])}">`;
    const extra = k === "date" && f.date_iso ? ` · ISO : ${f.date_iso}` : "";
    const g = gt && gt[k] !== undefined ? `<div class="gt">Vérité terrain : ${esc(gt[k])}</div>` : "";
    return `<div class="field"><label>${LABELS[k]}${extra ? `<small>${extra}</small>` : ""} ${badge}</label>${input}${g}</div>`;
  }).join("");
  $("#fields").querySelectorAll("[data-k]").forEach((el) => el.oninput = () => { lastResult.fields[el.dataset.k] = el.value; renderJson(); });
  $("#score").textContent = n ? `${ok}/${n} champs corrects` : "";

  // comparaison regex / ML
  const c = d.comparison || {};
  const head = `<tr><th>Champ</th><th>Regex</th><th>Classifieur</th>${gt ? "<th>Vérité</th>" : ""}</tr>`;
  $("#cmp").innerHTML = head + FIELDS.map((k) => {
    const a = (c.regex || {})[k] || "", b = (c.ml || {})[k] || "";
    const diff = compact(a) !== compact(b) ? "diff" : "";
    const mk = (v) => gt && gt[k] !== undefined ? (match(k, v, gt[k]) ? " ✓" : " ✗") : "";
    return `<tr><td>${LABELS[k]}</td><td class="${diff}">${esc(a)}${mk(a)}</td><td class="${diff}">${esc(b)}${mk(b)}</td>${gt ? `<td>${esc(gt[k] ?? "")}</td>` : ""}</tr>`;
  }).join("");

  // texte OCR
  $("#ocr-text").innerHTML = page.lines.map((l, i) =>
    `<div class="${l.label && l.label !== "other" ? "l-" + l.label : ""}" title="confiance ${l.conf}%${l.label ? " · " + l.label : ""}"><b>${i + 1}</b>${esc(l.text)}</div>`).join("");
  $("#nlines").textContent = `${page.lines.length} lignes`;
  $("#ttotal").textContent = `${d.total_ms} ms`;
  renderJson();
}

function exportObj() {
  const d = lastResult;
  return { fichier: d.filename, methode: d.method, champs: d.fields };
}
function renderJson() { $("#json").textContent = JSON.stringify(exportObj(), null, 2); }

function download(name, text, type) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name; a.click(); URL.revokeObjectURL(a.href);
}
const base = () => (lastResult.filename || "document").replace(/\.[^.]+$/, "");
$("#dl-json").onclick = () => download(base() + ".json", JSON.stringify(exportObj(), null, 2), "application/json");
$("#dl-csv").onclick = () => {
  const cols = ["fichier", "methode", ...FIELDS, "date_iso"];
  const row = [lastResult.filename, lastResult.method, ...FIELDS.map((k) => lastResult.fields[k]), lastResult.fields.date_iso];
  const q = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  download(base() + ".csv", "﻿" + cols.join(";") + "\n" + row.map(q).join(";") + "\n", "text/csv");
};
$("#copy").onclick = async () => {
  await navigator.clipboard.writeText(JSON.stringify(exportObj(), null, 2));
  $("#copy").textContent = "Copié ✓"; setTimeout(() => ($("#copy").textContent = "Copier"), 1200);
};

// ---------------- évaluation
let metricsLoaded = false;
async function loadMetrics() {
  if (metricsLoaded) return;
  const r = await fetch("/api/metrics");
  if (!r.ok) { $("#m-chart").textContent = "metrics.json introuvable."; return; }
  const m = await r.json();
  metricsLoaded = true;
  $("#m-split").textContent = `${m.n_train} tickets d'entraînement · ${m.n_test} de test`;
  const F = ["company", "address", "date", "total"];
  const pct = (v) => Math.round(v * 1000) / 10;
  $("#m-chart").innerHTML = F.map((f) => `
    <div class="bar-group"><div class="bar-cols">
      <div class="bar c-regex" style="height:${m.regex[f].exact_match * 100}%"><span>${pct(m.regex[f].exact_match)}</span></div>
      <div class="bar c-ml" style="height:${m.ml[f].exact_match * 100}%"><span>${pct(m.ml[f].exact_match)}</span></div>
      <div class="bar c-ceil" style="height:${m.ocr_ceiling[f] * 100}%"><span>${pct(m.ocr_ceiling[f])}</span></div>
    </div><h4>${LABELS[f]}</h4></div>`).join("");
  $("#m-table").innerHTML = `<tr><th>Champ</th><th class="num">Regex<br>exact / sim.</th><th class="num">Classifieur<br>exact / sim.</th><th class="num">Plafond OCR</th></tr>` +
    F.map((f) => `<tr><td>${LABELS[f]}</td><td class="num">${pct(m.regex[f].exact_match)} % / ${pct(m.regex[f].similarity)} %</td>
      <td class="num">${pct(m.ml[f].exact_match)} % / ${pct(m.ml[f].similarity)} %</td><td class="num">${pct(m.ocr_ceiling[f])} %</td></tr>`).join("") +
    `<tr><td><b>Moyenne</b></td><td class="num"><b>${pct(m.regex.mean_exact_match)} %</b></td><td class="num"><b>${pct(m.ml.mean_exact_match)} %</b></td><td></td></tr>
     <tr><td>4 champs corrects</td><td class="num">${pct(m.regex.all_fields_correct)} %</td><td class="num">${pct(m.ml.all_fields_correct)} %</td><td></td></tr>`;
  const L = m.line_classification;
  $("#m-lines").innerHTML = `<tr><th>Classe</th><th class="num">Précision</th><th class="num">Rappel</th><th class="num">F1</th><th class="num">Support</th></tr>` +
    ["company", "address", "date", "total", "other"].map((c) => `<tr><td>${c}</td><td class="num">${pct(L[c].precision)}</td><td class="num">${pct(L[c].recall)}</td><td class="num">${pct(L[c]["f1-score"])}</td><td class="num">${L[c].support}</td></tr>`).join("") +
    `<tr><td><b>Accuracy</b></td><td></td><td></td><td class="num"><b>${pct(L.accuracy)}</b></td><td></td></tr>`;
}
