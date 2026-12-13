// Builds docs/Dholuo_Health_ASR_Presentation.pptx
//
//   npm install pptxgenjs            (once)
//   node docs/presentation/build_presentation.js
//
// The results slides are built from results/summary.csv, results/*_metrics.json and
// results/figures/*.png (written by notebook 02 or scripts/run_all.sh). The script stops if they are missing.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("./apply_theme.js");

const ROOT = path.resolve(__dirname, "..", "..");
const RES = process.env.RESULTS_DIR || path.join(ROOT, "results");  // override only for testing
const FIG = path.join(RES, "figures");
const OUT = process.env.DECK_OUT || path.join(ROOT, "docs", "Dholuo_Health_ASR_Presentation.pptx");
const REPO = "github.com/jeffvun/dholuo-health-asr";

// Lake Victoria palette: deep lake water dominates, sunset orange is the one accent.
const THEME = {
  name: "Dholuo Lake",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1A1F24", lt1: "FFFFFF", dk2: "0B3C49", lt2: "EAF2F4",
    accent1: "1F6F8B", accent2: "E8A33D", accent3: "C8553D", accent4: "7B8794",
    accent5: "2E7D5B", accent6: "9AA5B1", hlink: "1F6F8B", folHlink: "0B3C49",
  },
};
const HEX = THEME.colors;

// ------------------------------------------------------------------ results (optional)
function readCsv(p) {
  if (!fs.existsSync(p)) return null;
  const lines = fs.readFileSync(p, "utf8").trim().split(/\r?\n/);
  const head = lines[0].split(",");
  return lines.slice(1).map((l) => Object.fromEntries(l.split(",").map((v, i) => [head[i], v])));
}
function readJson(p) { return fs.existsSync(p) ? JSON.parse(fs.readFileSync(p, "utf8")) : null; }
const summary = readCsv(path.join(RES, "summary.csv"));
const ft = readJson(path.join(RES, "finetuned_metrics.json"));
const wz = readJson(path.join(RES, "whisper_zero_metrics.json"));
const mz = readJson(path.join(RES, "mms_zero_metrics.json"));
const stats = readJson(path.join(ROOT, "data", "processed", "data_stats.json"));
const tlog = readJson(path.join(RES, "training_log.json"));
const fig = (n) => { const p = path.join(FIG, n); return fs.existsSync(p) ? p : null; };
const HAVE = !!(summary && ft);
if (!HAVE) {
  console.error("No results found in results/. Run training and evaluation first (notebook 02 or scripts/run_all.sh).");
  process.exit(1);
}
const pct = (x) => `${(100 * x).toFixed(1)}%`;

// ------------------------------------------------------------------ deck + layouts
const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.author = "Joseph Vunanga, Nathan Omeri, Neville Masheti";
pres.title = "Dholuo Health ASR";
pres.subject = "Strathmore University NLP Mini Project 2026";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "Dark title",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.25, w: 8.8, h: 1.5, fontSize: 38, bold: true, color: C.background1, valign: "bottom", align: "left", fontFace: THEME.headFontFace }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 2.9, w: 8.8, h: 0.9, fontSize: 18, color: "CFE3EA", valign: "top", align: "left" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "Content",
  background: { color: C.background1 },
  margin: [0.5, 0.5, 0.6, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.75, fontSize: 26, bold: true, color: C.text2, valign: "middle", align: "left", fontFace: THEME.headFontFace, margin: 0 }, text: "" } },
    { text: { text: "Dholuo Health ASR · Strathmore NLP Mini Project 2026", options: { x: 0.5, y: 5.2, w: 6, h: 0.3, fontSize: 10, color: C.accent4, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.3, fontSize: 10, color: C.accent4, align: "right" },
});

function content(title, section) {
  const s = pres.addSlide({ masterName: "Content", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}
const tx = (s, text, o) => s.addText(text, { isTextBox: true, fontSize: 14, color: C.text1, margin: 0, valign: "top", ...o });
function card(s, name, x, y, w, h, fill) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: name, x, y, w, h, rectRadius: 0.08, fill: { color: fill || C.background2 }, line: { color: fill || C.background2 } });
}
function numDot(s, n, x, y) {
  s.addShape(pres.shapes.OVAL, { objectName: `step-${n}`, x, y, w: 0.42, h: 0.42, fill: { color: C.accent1 }, line: { color: C.accent1 } });
  tx(s, String(n), { x, y, w: 0.42, h: 0.42, fontSize: 15, bold: true, color: C.background1, align: "center", valign: "middle" });
}

// ------------------------------------------------------------------ 1. title
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "Dark title", sectionTitle: "Introduction" });
s.addText("Dholuo Health ASR", { placeholder: "title" });
s.addText("Fine-tuning Whisper for Dholuo speech recognition in community health", { placeholder: "body" });
tx(s, [
  { text: "Joseph Vunanga (136371) · Nathan Omeri (225518) · Neville Masheti (138133)", options: { breakLine: true } },
  { text: "Strathmore University · MSc IT · NLP Mini Project 2026 · " + REPO },
], { x: 0.6, y: 4.3, w: 8.8, h: 0.7, fontSize: 13, color: "CFE3EA" });

// ------------------------------------------------------------------ 2. problem
s = content("Health workers hear Dholuo but record in English", "Introduction");
const stat = (name, x, big, label) => {
  card(s, name, x, 1.3, 2.8, 2.0);
  tx(s, big, { x: x + 0.25, y: 1.5, w: 2.3, h: 0.85, fontSize: 34, bold: true, color: C.accent1, fontFace: THEME.headFontFace });
  tx(s, label, { x: x + 0.25, y: 2.4, w: 2.3, h: 0.8, fontSize: 13, color: C.text1 });
};
stat("stat-hiv", 0.5, "11.4%", "adult HIV prevalence in Homa Bay, vs 3.3% nationally");
stat("stat-chp", 3.6, "100,000+", "Community Health Promoters on eCHIS phones (2024)");
stat("stat-whisper", 6.7, "0 of 100", "Whisper languages that are Dholuo");
tx(s, "Patients in Kisumu, Homa Bay, Siaya and Migori often speak Dholuo first. Health tools work in English and Kiswahili, so workers translate on the spot. Detail is lost, time is lost, and patients' own words never reach the record.",
  { x: 0.5, y: 3.6, w: 9.0, h: 0.9, fontSize: 15 });
tx(s, "Sources: Nation Africa (2025) HIV county data; The Standard (July 2024) eCHIS rollout; OpenAI Whisper language list.", { x: 0.5, y: 4.75, w: 9, h: 0.3, fontSize: 10, color: C.accent4 });

// ------------------------------------------------------------------ 3. why Dholuo
s = content("Dholuo: big need, and now enough open data", "Introduction");
tx(s, [
  { text: "Dholuo (luo)", options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } },
  { text: "Western Nilotic; over 4.2 million speakers around Lake Victoria", options: { bullet: true, breakLine: true } },
  { text: "Latin script; tone carries meaning but is not written", options: { bullet: true, breakLine: true } },
  { text: "Spontaneous speech mixes in Kiswahili and English", options: { bullet: true, breakLine: true } },
  { text: "Two dialects in our data: Nyandwat and Milambo", options: { bullet: true } },
], { x: 0.5, y: 1.3, w: 4.0, h: 3.4, fontSize: 14, paraSpaceAfter: 6 });
const hdr = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 } } });
s.addTable([
  [hdr("Candidate"), hdr("Open data"), hdr("Decision")],
  [{ text: "Dholuo", options: { bold: true } }, "FLEURS (open), AfriVoices-KE 723 h (gated), DhoNam, Kencorpus", { text: "Chosen", options: { bold: true, color: C.accent1 } }],
  ["Mashi (DRC)", "No open, curated speech corpus", "Needs collection first"],
  ["Kikuyu, Kalenjin", "AfriVoices-KE (gated)", "Fewer text resources"],
], { objectName: "candidates-table", x: 4.8, y: 1.35, w: 4.7, colW: [1.3, 2.3, 1.1], fontSize: 12, color: C.text1, border: { type: "solid", pt: 0.5, color: "C9D6DB" }, margin: 0.06, valign: "middle" });

// ------------------------------------------------------------------ 4. dataset
pres.addSection({ title: "Data" });
s = content("FLEURS Luo: 10.5 hours of open, multi-speaker Dholuo", "Data");
const sp = ["train", "validation", "test"].map((k) => stats ? stats[k] : null);
s.addChart(pres.charts.BAR, [{ name: "Hours", labels: ["Test", "Validation", "Train"], values: [sp[2] ? sp[2].hours_kept : 0.96, sp[1] ? sp[1].hours_kept : 0.36, sp[0] ? sp[0].hours_kept : 9.17] }], {
  objectName: "hours-chart", x: 0.4, y: 1.2, w: 4.9, h: 3.6, barDir: "bar",
  chartColors: [HEX.accent2, HEX.accent4, HEX.accent1],
  showValue: true, dataLabelPosition: "outEnd", dataLabelColor: HEX.dk1, dataLabelFontSize: 12, dataLabelFontFace: "+mn-lt", dataLabelFormatCode: "0.00",
  showTitle: true, title: "Hours of audio after preparation", titleFontSize: 13, titleColor: HEX.dk2, titleFontFace: "+mn-lt",
  catAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt", valAxisHidden: true,
  valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false,
});
tx(s, [
  { text: "Source", options: { bold: true, color: C.text2, breakLine: true } },
  { text: "Google FLEURS, Luo (Kenya); read Wikipedia sentences, up to 3 speakers each. CC BY 4.0.", options: { breakLine: true } },
  { text: " ", options: { fontSize: 6, breakLine: true } },
  { text: "Splits", options: { bold: true, color: C.text2, breakLine: true } },
  { text: "2,299 train · 101 validation · 254 test clips; sentence-disjoint; 1,753 female and 989 male recordings", options: { breakLine: true } },
  { text: " ", options: { fontSize: 6, breakLine: true } },
  { text: "Next", options: { bold: true, color: C.text2, breakLine: true } },
  { text: "AfriVoices-KE (723 h, Maseno) is gated; access requested. The pipeline already supports it." },
], { x: 5.6, y: 1.3, w: 3.9, h: 3.6, fontSize: 13 });
tx(s, "Source: Conneau et al. (2023), FLEURS, IEEE SLT 2022.", { x: 0.5, y: 4.85, w: 9, h: 0.3, fontSize: 10, color: C.accent4 });

// ------------------------------------------------------------------ 5. preparation
s = content("Six steps turn raw rows into clean training data", "Data");
const steps = [
  ["Pick the transcript", "Raw FLEURS transcription with case and punctuation; drop empty rows"],
  ["Standardise audio", "Mono, 16 kHz; keep 1–30 s clips (88 dropped); drop silence"],
  ["Normalise text", "NFC, one apostrophe (ng'ato), no tags, lower-case, no punctuation"],
  ["De-duplicate", "Remove repeated speaker + sentence pairs"],
  ["Keep splits clean", "Official splits; no recording in two splits"],
  ["Extract features", "80-bin log-Mel at training time; Whisper BPE labels"],
];
steps.forEach(([t, d], i) => {
  const col = i % 3, row = Math.floor(i / 3);
  const x = 0.5 + col * 3.05, y = 1.3 + row * 1.85;
  card(s, `prep-card-${i + 1}`, x, y, 2.85, 1.6);
  numDot(s, i + 1, x + 0.2, y + 0.2);
  tx(s, t, { x: x + 0.75, y: y + 0.22, w: 1.95, h: 0.4, fontSize: 15, bold: true, color: C.text2, valign: "middle" });
  tx(s, d, { x: x + 0.2, y: y + 0.75, w: 2.5, h: 0.8, fontSize: 12 });
});

// ------------------------------------------------------------------ 6. model choice
pres.addSection({ title: "Method" });
s = content("Whisper-small is the base; MMS is the baseline", "Method");
const models = [
  ["Whisper-small", "Chosen base model", ["242M params, encoder–decoder", "Learned from 680,000 h of speech, incl. Kiswahili", "Decoder learns Dholuo spelling", "Fits a free T4 with LoRA"], C.accent1],
  ["Whisper-medium / large", "Not chosen", ["0.8–1.6B params", "Better, but too big for a free GPU", "Future work"], C.accent4],
  ["MMS-1B-all", "Zero-shot baseline", ["wav2vec 2.0 CTC, 1,162 languages", "Mostly read religious text", "No language model; CC BY-NC"], C.accent4],
];
models.forEach(([n, tag, lines, col], i) => {
  const x = 0.5 + i * 3.05;
  card(s, `model-${i + 1}`, x, 1.3, 2.85, 3.5, i === 0 ? C.background2 : "F5F7F8");
  tx(s, n, { x: x + 0.2, y: 1.45, w: 2.5, h: 0.45, fontSize: 17, bold: true, color: C.text2 });
  tx(s, tag, { x: x + 0.2, y: 1.9, w: 2.5, h: 0.3, fontSize: 12, bold: true, color: col });
  tx(s, lines.map((l, j) => ({ text: l, options: { bullet: true, breakLine: j < lines.length - 1 } })), { x: x + 0.2, y: 2.35, w: 2.5, h: 2.3, fontSize: 13, paraSpaceAfter: 6 });
});

// ------------------------------------------------------------------ 7. LoRA
s = content("LoRA trains 5% of the model; the rest stays frozen", "Method");
tx(s, [
  { text: "h = W x + (α / r) · B A x", options: { bold: true, fontSize: 20, color: C.text2, fontFace: THEME.headFontFace, breakLine: true } },
  { text: " ", options: { fontSize: 6, breakLine: true } },
  { text: "W stays frozen; only the small matrices A and B learn", options: { bullet: true, breakLine: true } },
  { text: "On q, k, v, out, fc1, fc2 in encoder and decoder", options: { bullet: true, breakLine: true } },
  { text: "Encoder adapts to Dholuo sounds, decoder to its spelling", options: { bullet: true, breakLine: true } },
  { text: "Kiswahili token <|sw|> as the language prompt", options: { bullet: true } },
], { x: 0.5, y: 1.3, w: 5.0, h: 2.8, fontSize: 14, paraSpaceAfter: 6 });
[["12.98M", "trainable parameters"], ["5.1%", "of 254.7M total"], ["~52 MB", "adapter file to share"]].forEach(([b, l], i) => {
  const y = 1.3 + i * 1.12;
  card(s, `lora-stat-${i + 1}`, 6.0, y, 3.5, 0.95);
  tx(s, b, { x: 6.2, y: y + 0.12, w: 1.6, h: 0.7, fontSize: 26, bold: true, color: C.accent1, valign: "middle", fontFace: THEME.headFontFace });
  tx(s, l, { x: 7.8, y: y + 0.12, w: 1.6, h: 0.7, fontSize: 13, valign: "middle" });
});
tx(s, "r 32 · α 64 · dropout 0.05 · AdamW 5e-4 · warm-up 200 · batch 16 · 2,000 steps · fp16 · best checkpoint by validation WER (every 250 steps)", { x: 0.5, y: 4.6, w: 9, h: 0.35, fontSize: 12, color: C.accent4 });

// ------------------------------------------------------------------ 8. architecture
s = content("From corpus to transcript on a health worker's phone", "Method");
s.addImage({ path: path.join(ROOT, "docs", "assets", "system_overview.png"), x: 0.5, y: 1.25, w: 9.0, h: 3.55, altText: "System overview: FLEURS Luo (Kenya) to data preparation to LoRA fine-tuning to evaluation; the adapter powers the demo app from voice note to transcript to optional translation" });

// ------------------------------------------------------------------ 9. evaluation plan
s = content("Three systems, same unseen sentences, same scoring", "Method");
[["MMS-1B-all + luo adapter", "zero-shot; has seen FLEURS training audio"], ["Whisper-small", "same base, no fine-tuning"], ["Whisper-small + LoRA", "ours"]].forEach(([n, d], i) => {
  const y = 1.3 + i * 1.12;
  card(s, `system-${i + 1}`, 0.5, y, 4.0, 0.95, i === 2 ? "FBEBD3" : C.background2);
  tx(s, n, { x: 0.7, y: y + 0.12, w: 3.6, h: 0.4, fontSize: 15, bold: true, color: C.text2 });
  tx(s, d, { x: 0.7, y: y + 0.5, w: 3.6, h: 0.35, fontSize: 13 });
});
s.addTable([
  [hdr("Metric"), hdr("What it shows")],
  [{ text: "WER (primary)", options: { bold: true } }, "Word errors (S + D + I) / reference words"],
  ["CER", "Character errors; fair to spelling variation"],
  ["S / D / I rates", "Mishears, skips or invents words"],
  ["95% bootstrap CI", "Whether gaps between systems are real"],
  ["Top confusions", "Which words the model mixes up most"],
  ["Real-time factor", "Fast enough for live use"],
], { objectName: "metrics-table", x: 4.8, y: 1.3, w: 4.7, colW: [1.6, 3.1], fontSize: 12, color: C.text1, border: { type: "solid", pt: 0.5, color: "C9D6DB" }, margin: 0.06, valign: "middle" });

// ------------------------------------------------------------------ 10. results
pres.addSection({ title: "Results" });
s = content(HAVE ? `Fine-tuned model: ${pct(ft.wer)} WER on unseen sentences` : "Results: comparison of the three systems", "Results");
if (HAVE) {
  const rows = summary;
  s.addChart(pres.charts.BAR, [
    { name: "WER (%)", labels: rows.map((r) => r.System), values: rows.map((r) => +r["WER (%)"]) },
    { name: "CER (%)", labels: rows.map((r) => r.System), values: rows.map((r) => +r["CER (%)"]) },
  ], {
    objectName: "results-chart", x: 0.4, y: 1.2, w: 5.6, h: 3.7, barDir: "col", barGrouping: "clustered",
    chartColors: [HEX.accent1, HEX.accent2], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0",
    dataLabelColor: HEX.dk1, dataLabelFontSize: 11, dataLabelFontFace: "+mn-lt",
    catAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt", valAxisHidden: true,
    valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: true, legendPos: "t", legendFontSize: 11, legendFontFace: "+mn-lt",
  });
  const lines = [];
  if (wz) lines.push(`vs Whisper zero-shot: ${pct(wz.wer)} → ${pct(ft.wer)} WER (${(100 * (wz.wer - ft.wer) / wz.wer).toFixed(0)}% relative change)`);
  if (mz) lines.push(`vs MMS zero-shot: ${pct(mz.wer)} → ${pct(ft.wer)} WER`);
  lines.push(`95% CI of our WER: ${pct(ft.wer_ci95[0])}–${pct(ft.wer_ci95[1])}`);
  lines.push(`CER ${pct(ft.cer)} · exact match ${pct(ft.exact_match_rate)} · RTF ${ft.rtf}`);
  tx(s, lines.map((l, i) => ({ text: l, options: { bullet: true, breakLine: i < lines.length - 1 } })), { x: 6.2, y: 1.4, w: 3.3, h: 3.4, fontSize: 13, paraSpaceAfter: 8 });
} else {
  card(s, "pending-panel", 0.5, 1.3, 9.0, 3.5);
  tx(s, "Numbers pending the training run", { x: 0.8, y: 1.5, w: 8.4, h: 0.5, fontSize: 20, bold: true, color: C.text2 });
  tx(s, [
    { text: "This slide fills itself with the WER/CER chart and the gains over both baselines once training and evaluation have run:", options: { breakLine: true } },
    { text: " ", options: { fontSize: 6, breakLine: true } },
    { text: "Run notebooks/02_finetune_whisper_lora_colab.ipynb (or bash scripts/run_all.sh) on a GPU", options: { bullet: { type: "number" }, breakLine: true } },
    { text: "Rebuild the deck: node docs/presentation/build_presentation.js", options: { bullet: { type: "number" } } },
  ], { x: 0.8, y: 2.15, w: 8.4, h: 2.4, fontSize: 15, paraSpaceAfter: 6 });
}

// ------------------------------------------------------------------ 11. analysis
s = content("Where the model still makes mistakes", "Results");
const curves = fig("fig_training_curves.png"), groups = fig("fig_wer_by_group.png"), errs = fig("fig_error_types.png");
const bd = ft.breakdown || {};
const groupsVary = Object.values(bd).some((g) => Object.keys(g).length > 1);
const conf = readCsv(path.join(RES, "top_confusions.csv")) || [];
if (HAVE && curves && (groups || errs)) {
  s.addImage({ path: curves, x: 0.4, y: 1.25, w: 4.5, h: 2.35, sizing: { type: "contain", w: 4.5, h: 2.35 }, altText: "Training and validation loss and validation WER by step" });
  s.addImage({ path: (groupsVary && groups) || errs, x: 5.1, y: 1.25, w: 4.5, h: 2.35, sizing: { type: "contain", w: 4.5, h: 2.35 }, altText: groupsVary ? "WER broken down by group" : "Substitution, deletion and insertion rates per system" });
  const notes = [];
  if (conf.length) notes.push("Top confusions (reference → output): " + conf.slice(0, 5).map((r) => `${r.reference} → ${r.hypothesis} (${r.count})`).join(", "));
  for (const g of ["gender", "type", "dialect"]) {
    if (bd[g] && Object.keys(bd[g]).length > 1) notes.push(`By ${g}: ` + Object.entries(bd[g]).map(([k, v]) => `${k} ${pct(v.wer)} (${v.utterances} clips)`).join(", "));
  }
  notes.push(`Errors: substitutions ${pct(ft.sub_rate)}, deletions ${pct(ft.del_rate)}, insertions ${pct(ft.ins_rate)}`);
  tx(s, notes.map((l, i) => ({ text: l, options: { bullet: true, breakLine: i < notes.length - 1 } })), { x: 0.5, y: 3.8, w: 9, h: 1.2, fontSize: 13, paraSpaceAfter: 4 });
} else {
  card(s, "pending-analysis", 0.5, 1.3, 9.0, 3.5);
  tx(s, "Error analysis produced by src/report.py", { x: 0.8, y: 1.5, w: 8.4, h: 0.5, fontSize: 20, bold: true, color: C.text2 });
  tx(s, [
    { text: "Training curves: loss and validation WER every 500 steps", options: { bullet: true, breakLine: true } },
    { text: "WER for read vs spontaneous speech, Nyandwat vs Milambo, and each domain", options: { bullet: true, breakLine: true } },
    { text: "Substitution, deletion and insertion rates", options: { bullet: true, breakLine: true } },
    { text: "Most frequent word confusions (apostrophes, code-switching)", options: { bullet: true } },
  ], { x: 0.8, y: 2.15, w: 8.4, h: 2.4, fontSize: 15, paraSpaceAfter: 6 });
}

// ------------------------------------------------------------------ 12. demo
pres.addSection({ title: "Demo and conclusion" });
s = content("Demo: speak Dholuo, get a transcript in seconds", "Demo and conclusion");
const flow = [["Record or upload", "Dholuo voice note from a home visit"], ["Dholuo transcript", "Fine-tuned Whisper, 30 s windows"], ["Optional translation", "NLLB-200 to Kiswahili or English, marked as machine output"]];
flow.forEach(([n, d], i) => {
  const x = 0.5 + i * 3.1;
  card(s, `demo-${i + 1}`, x, 1.35, 2.7, 1.55, i === 1 ? "FBEBD3" : C.background2);
  tx(s, n, { x: x + 0.2, y: 1.5, w: 2.3, h: 0.45, fontSize: 16, bold: true, color: C.text2 });
  tx(s, d, { x: x + 0.2, y: 1.95, w: 2.3, h: 0.85, fontSize: 13 });
  if (i < 2) s.addShape(pres.shapes.RIGHT_ARROW, { objectName: `demo-arrow-${i + 1}`, x: x + 2.76, y: 1.95, w: 0.28, h: 0.35, fill: { color: C.accent4 }, line: { color: C.accent4 } });
});
tx(s, [
  { text: "Run it: python app/app.py --share  (Gradio, works on Colab or a laptop)", options: { bold: true, color: C.text2, breakLine: true } },
  { text: " ", options: { fontSize: 6, breakLine: true } },
  { text: "Patients' own words reach the record", options: { bullet: true, breakLine: true } },
  { text: "Clinicians who don't speak Dholuo can follow up", options: { bullet: true, breakLine: true } },
  { text: "Next: voice-filled eCHIS forms and health information lines", options: { bullet: true } },
], { x: 0.5, y: 3.2, w: 9.0, h: 1.8, fontSize: 14, paraSpaceAfter: 4 });

// ------------------------------------------------------------------ 13. findings
s = content("Key findings and next steps", "Demo and conclusion");
const findings = HAVE
  ? [
      wz ? `LoRA fine-tuning on ${tlog ? tlog.train_clips + " clips" : "30 h"}: WER ${pct(wz.wer)} (zero-shot Whisper) → ${pct(ft.wer)}` : `Fine-tuned WER ${pct(ft.wer)}`,
      mz ? `MMS zero-shot, the existing open Dholuo model: ${pct(mz.wer)} WER` : "MMS zero-shot baseline not run",
      "Only 5.1% of parameters trained; a ~52 MB adapter runs on top of public weights",
      "9.2 h of open FLEURS speech was enough to adapt Whisper to Dholuo",
    ]
  : [
      "Dholuo now has enough open speech (~723 h) to build ASR",
      "Whisper has no Dholuo token; a Kiswahili proxy prompt plus LoRA adapts it",
      "Only 5.1% of parameters are trained; the adapter is ~52 MB",
      "Full pipeline is tested end to end (pytest) and reproducible on a free T4",
    ];
card(s, "findings-card", 0.5, 1.3, 4.35, 3.6);
tx(s, "What we found", { x: 0.7, y: 1.45, w: 4.0, h: 0.4, fontSize: 17, bold: true, color: C.text2 });
tx(s, findings.map((l, i) => ({ text: l, options: { bullet: true, breakLine: i < findings.length - 1 } })), { x: 0.7, y: 1.95, w: 3.95, h: 2.85, fontSize: 13, paraSpaceAfter: 6 });
card(s, "next-card", 5.15, 1.3, 4.35, 3.6, "F5F7F8");
tx(s, "Limits and next steps", { x: 5.35, y: 1.45, w: 4.0, h: 0.4, fontSize: 17, bold: true, color: C.text2 });
const nexts = ["Train on AfriVoices-KE (723 h, spontaneous speech) once access is granted", "Handle code-switching and unwritten tone", "Test with CHPs on real phone audio", "Not a medical device: a person reviews every transcript; consent and secure storage under Kenya's Data Protection Act"];
tx(s, nexts.map((l, i) => ({ text: l, options: { bullet: true, breakLine: i < nexts.length - 1 } })), { x: 5.35, y: 1.95, w: 3.95, h: 2.85, fontSize: 13, paraSpaceAfter: 6 });

// ------------------------------------------------------------------ 14. close
s = pres.addSlide({ masterName: "Dark title", sectionTitle: "Demo and conclusion" });
s.addText("Erokamano — thank you", { placeholder: "title" });
s.addText("Questions?", { placeholder: "body" });
tx(s, [
  { text: "Code, data manifests, model and results: " + REPO, options: { breakLine: true } },
  { text: "Joseph Vunanga · Nathan Omeri · Neville Masheti" },
], { x: 0.6, y: 4.3, w: 8.8, h: 0.7, fontSize: 13, color: "CFE3EA" });

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log(`Wrote ${OUT} (results ${HAVE ? "included" : "pending"})`);
})();
