#!/usr/bin/env python3
"""Build the organisers' final report (PDF) and the architecture diagram (SVG + PNG).

    python final_report/build_report.py

Reads only the hash-verified results in outputs/ and data/; renders with Chromium (Playwright)
so that all Bengali text is shaped correctly.  Outputs go to final_report/out/.
"""
import html
import json
import re
import subprocess
from pathlib import Path

import pandas as pd

import architecture
import proof
from charts import AQUA, BLUE, ORANGE, esc, hbar, lines, vbar

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "outputs"
DST = HERE / "out"
FIG = DST / "figures"
DST.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

BN_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
TEAM = "JUSL Health Home"
INSTITUTION = "Jadavpur University, Kolkata, India"
MEMBERS = ["Adrija Chowdhury (team lead)", "Shourjyo Bhattacharya", "Sourashish Mitra", "Sounak Roy"]


def node(*args):
    subprocess.run(["node", str(HERE / "render.js"), *map(str, args)], check=True)


def table(df, cls="", fmt=None, bengali_cols=(), breakable=False):
    cls = (cls + " breakable") if breakable else cls
    fmt = fmt or {}
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    rows = []
    for rec in df.astype(object).to_dict("records"):
        cells = []
        for c in df.columns:
            v = rec[c]
            if hasattr(v, "item"):
                v = v.item()
            s = fmt[c].format(v) if c in fmt else str(v)
            cl = ' class="bn"' if c in bengali_cols else (' class="num"' if isinstance(v, (int, float)) and c not in bengali_cols else "")
            cells.append(f"<td{cl}>{esc(s)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def embed_fonts(svg):
    """Embed subsetted Noto Sans / Noto Sans Bengali so the standalone SVG renders Bengali anywhere."""
    import base64, io, re as _re
    from fontTools import subset
    from fontTools.ttLib import TTFont
    chars = "".join(sorted(set(_re.sub(r"<[^>]+>", " ", svg)))) + "…→×≈"
    faces = []
    for fam, weight, path in [("Noto Sans", 400, "NotoSans-Regular"), ("Noto Sans", 700, "NotoSans-Bold"),
                              ("Noto Sans Bengali", 400, "NotoSansBengali-Regular"), ("Noto Sans Bengali", 700, "NotoSansBengali-Bold")]:
        f = TTFont(f"/usr/share/fonts/truetype/noto/{path}.ttf")
        opts = subset.Options(); opts.layout_features = ["*"]; opts.name_IDs = ["*"]
        sub = subset.Subsetter(opts); sub.populate(text=chars); sub.subset(f)
        buf = io.BytesIO(); f.save(buf)
        b64 = base64.b64encode(buf.getvalue()).decode()
        faces.append(f"@font-face{{font-family:'{fam}';font-weight:{weight};src:url(data:font/ttf;base64,{b64}) format('truetype');}}")
    return svg.replace("<defs>", "<defs><style>" + "".join(faces) + "</style>", 1)


def figure(svg, name, caption):
    (FIG / f"{name}.svg").write_text(svg, encoding="utf-8")
    return f'<figure>{svg}<figcaption>{caption}</figcaption></figure>'


# ============================================================================ data
eda = pd.read_csv(OUT / "eda_entity_frequency.csv")
pred = pd.read_csv(OUT / "test_entity_frequency.csv")
cv = pd.read_csv(OUT / "ner_cv_results.csv")
per = pd.read_csv(OUT / "ner_cv_per_type_domain_heldout.csv").rename(columns={"Unnamed: 0": "type"})
lc = pd.read_csv(OUT / "ner_learning_curve.csv")
sel = pd.read_csv(OUT / "cluster_selection.csv")
ccfg = json.loads((OUT / "cluster_config.json").read_text())
csum = pd.read_csv(OUT / "cluster_summary.csv")
rag = pd.read_csv(OUT / "rag_answers.csv")
rag_t = pd.read_csv(OUT / "rag_answers_team_corpus_only.csv")
spans = pd.read_csv(OUT / "ner_predictions_spans.csv")
tnotes = pd.read_csv(ROOT / "data/round2/test_notes.csv")
manifest = json.loads((OUT / "run_manifest.json").read_text())

full_r = cv[(cv.evaluation.str.startswith("random")) & (cv.model.str.startswith("full"))].iloc[0]
full_d = cv[(cv.evaluation.str.startswith("domain")) & (cv.model.str.startswith("full"))].iloc[0]
types = ["DIAGNOSIS", "SYMPTOM", "MEDICATION", "DOSAGE", "TEST", "TEST_RESULT", "BODY_SITE", "PROCEDURE",
         "TEMPORAL", "NEGATION_UNCERTAINTY"]
n_cfg = len(sel)
sil, dbi = ccfg["silhouette"], ccfg["davies_bouldin"]
n_def_hit = int((rag.n_matched_notes > 0).sum())
n_def_any = int(((rag.n_matched_notes + rag.n_partial_notes) > 0).sum())
n_team_any = int(((rag_t.n_matched_notes + rag_t.n_partial_notes) > 0).sum())
n_team_hit = int((rag_t.n_matched_notes > 0).sum())

# ============================================================================ charts
figs = {}
order = list(eda.sort_values("spans", ascending=False)["type"])
e_share = dict(zip(eda.type, eda["share_%"]))
p_share = dict(zip(pred.type, pred["share_%"]))
figs["dist"] = figure(hbar(
    "Entity-type distribution: team gold corpus vs. predictions on released notes",
    order, [("Team corpus (gold, 2,899 spans)", BLUE, [e_share[t] for t in order]),
            ("Released notes (predicted, 37,619 spans)", ORANGE, [p_share[t] for t in order])],
    xlabel="Share of all entity spans (%)", ylabel="Entity type", xmax=30, xticks=[0, 5, 10, 15, 20, 25, 30],
    left=190, row_h=34), "fig_entity_distribution",
    "<b>Figure 2.</b> Share of each entity type in our annotated corpus (gold) and in the NER output on the 1,691 released notes.")

cfg_names = ["Full model\n(lexicon + section)", "No gazetteer\nlexicon", "No section\nfeatures", "Plain CRF\n(neither)"]
cfg_keys = ["full", "no gazetteer", "no section", "neither"]
val = lambda ev, k: float(cv[(cv.evaluation.str.startswith(ev)) & (cv.model.str.startswith(k))].f1.iloc[0])
figs["abl"] = figure(vbar(
    "NER ablation: entity-level F1 under two cross-validation schemes",
    cfg_names, [("Random 5-fold (by note)", BLUE, [val("random", k) for k in cfg_keys]),
                ("Domain-held-out 5-fold", ORANGE, [val("domain", k) for k in cfg_keys])],
    xlabel="Model configuration", ylabel="Entity-level micro F1 (seqeval)", ymax=1.0,
    yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0], fmt="{:.3f}", height=360), "fig_ner_ablation",
    "<b>Figure 3.</b> Ablation of the two feature families. The gazetteer is worth 4.7 F1 points when whole clinical domains are held out.")

per_i = per.set_index("type")
figs["per"] = figure(vbar(
    "NER per-entity-type precision, recall and F1 (domain-held-out 5-fold CV)",
    [t.replace("NEGATION_UNCERTAINTY", "NEG_UNCERT.") for t in types],
    [("Precision", BLUE, [per_i.loc[t, "precision"] for t in types]),
     ("Recall", ORANGE, [per_i.loc[t, "recall"] for t in types]),
     ("F1", AQUA, [per_i.loc[t, "f1-score"] for t in types])],
    xlabel="Entity type", ylabel="Score", ymax=1.0, yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0], label_values=False,
    rotate_xticks=30, height=390, cat_font=10.5), "fig_ner_per_type",
    "<b>Figure 4.</b> Per-type scores under domain hold-out (exact span and type match). Exact values are in Table 3.")

figs["lc"] = figure(lines(
    "NER learning curve (fixed 40-note hold-out set, growing training set)",
    [("Precision", BLUE, list(zip(lc.train_tokens, lc.precision))),
     ("Recall", ORANGE, list(zip(lc.train_tokens, lc.recall))),
     ("F1", AQUA, list(zip(lc.train_tokens, lc.f1)))],
    xlabel="Number of training tokens", ylabel="Entity-level score", xlim=(0, 10500),
    xticks=[0, 2000, 4000, 6000, 8000, 10000], ylim=(0.75, 0.95), yticks=[0.75, 0.8, 0.85, 0.9, 0.95],
    yfmt="{:.2f}", highlight=(612, "Round-1 size (612 tokens)"), height=340), "fig_ner_learning_curve",
    "<b>Figure 5.</b> Growing the corpus from 1 k to 10 k training tokens raised held-out F1 from 0.81 to 0.90; "
    "the Round-1 corpus (612 tokens) would sit left of the first point.")

km = sel[sel.algorithm == "kmeans"].sort_values("param")
wd = sel[sel.algorithm == "ward"].sort_values("param")
lv = sel[sel.algorithm == "louvain"].sort_values("param")
lv_pts = lambda col: [(r.n_clusters, r[col], f"res {r.param:g}") for _, r in lv.iterrows()]
figs["sil"] = figure(lines(
    "Clustering model selection (1): silhouette vs. number of clusters",
    [("k-means", BLUE, list(zip(km.n_clusters, km.silhouette))), ("Ward", ORANGE, list(zip(wd.n_clusters, wd.silhouette)))],
    points=[("Louvain (4 resolutions)", AQUA, lv_pts("silhouette"))],
    xlabel="Number of clusters", ylabel="Silhouette (cosine, higher is better)", xlim=(10, 210),
    xticks=[20, 40, 60, 80, 100, 120, 140, 160, 180, 200], ylim=(0.4, 0.8), yticks=[0.4, 0.5, 0.6, 0.7, 0.8],
    yfmt="{:.1f}", highlight=(90, "selected: Ward, 90 clusters"), height=330), "fig_cluster_silhouette",
    "<b>Figure 6.</b> Silhouette for all 42 candidate clusterings of the 1,691 released notes. It rises to a peak at 80–90 clusters.")
figs["dbi"] = figure(lines(
    "Clustering model selection (2): Davies–Bouldin index vs. number of clusters",
    [("k-means", BLUE, list(zip(km.n_clusters, km.davies_bouldin))), ("Ward", ORANGE, list(zip(wd.n_clusters, wd.davies_bouldin)))],
    points=[("Louvain (4 resolutions)", AQUA, lv_pts("davies_bouldin"))],
    xlabel="Number of clusters", ylabel="Davies–Bouldin (lower is better)", xlim=(10, 210),
    xticks=[20, 40, 60, 80, 100, 120, 140, 160, 180, 200], ylim=(0.6, 1.8), yticks=[0.6, 0.9, 1.2, 1.5, 1.8],
    yfmt="{:.1f}", highlight=(90, "selected"), height=330), "fig_cluster_dbi",
    "<b>Figure 7.</b> Davies–Bouldin index for the same candidates. The selected Ward-90 solution has the lowest value (0.717).")


def first_item(s):
    return re.sub(r"\s*\(\d+\)$", "", str(s).split(";")[0]).strip()


top = csum.head(12)
figs["clus"] = figure(hbar(
    "The 12 largest phenotype clusters (named by their most frequent predicted diagnosis)",
    [f"C{int(r.cluster)} · {first_item(r.top_diagnoses)}" for _, r in top.iterrows()],
    [("Notes", BLUE, list(top["size"]))], xlabel="Number of notes in cluster", ylabel="Cluster",
    xmax=50, xticks=[0, 10, 20, 30, 40, 50], fmt="{:.0f}", left=290, row_h=27, cat_font=13), "fig_clusters_top12",
    "<b>Figure 8.</b> Cluster sizes, labelled in Bengali with the most frequent predicted DIAGNOSIS in each cluster. "
    "All 90 clusters are listed in <code>outputs/cluster_summary.csv</code>.")

qids = list(rag.query_id)
fl = lambda v: None if v <= 0 else float(v)
figs["rag"] = figure(vbar(
    "RAG: released-set queries answered with notes that meet every condition",
    [q.replace("q", "") for q in qids],
    [("Default KB (team + released notes)", BLUE, [fl(v) for v in rag.n_matched_notes]),
     ("Strict team-only KB (232 notes)", ORANGE, [fl(v) for v in rag_t.set_index("query_id").loc[qids].n_matched_notes])],
    xlabel="Query number (q01–q30)", ylabel="Notes meeting all conditions (log scale)", ymin=1, ymax=300, log=True,
    yticks=[1, 3, 10, 30, 100, 300], label_values=False, height=340, cat_font=10,
    subtitle="Zero values are not drawn (q20 in both settings, q17 team-only); those queries return labelled partial matches or say that nothing matched."),
    "fig_rag_matches",
    "<b>Figure 9.</b> Size of the answer set for each of the 30 released queries in both knowledge-base settings.")

map_svg, map_sil = proof.cluster_map_svg()
figs["map"] = figure(map_svg, "fig_cluster_map",
    "<b>Figure 8.</b> Every released note as a point in the first two principal components of its 64-d entity representation. "
    "The coloured groups are tight and well separated, which is what the silhouette of 0.777 measures.")
figs["len"] = figure(proof.note_length_svg(), "fig_note_length",
    "<b>Figure 2.</b> Our corpus mixes very short informal notes with ~60–100-token structured notes; the released notes are all structured and longer.")
figs["cooc"] = figure(proof.cooccurrence_svg(), "fig_entity_cooccurrence",
    "<b>Figure 2.</b> Entity-type co-occurrence in the predicted entities. For example, notes with MEDICATION almost always also contain DOSAGE, "
    "the footprint of prescription templates.")
figs["dxmed"] = figure(proof.dx_med_svg(), "fig_dx_medication_pairs",
    "<b>Figure 2.</b> Diagnosis → medication relations recovered from the NER output (Bengali labels, verbatim predicted surface forms).")

# ============================================================================ architecture
arch_svg = architecture.build()
(DST / "MedBhasha_JUSL_Health_Home_architecture.svg").write_text(embed_fonts(arch_svg), encoding="utf-8")
arch_html = DST / "_arch.html"
arch_html.write_text('<!doctype html><meta charset="utf-8"><style>html,body{margin:0}</style>' + arch_svg, encoding="utf-8")
node("png", arch_html, DST / "MedBhasha_JUSL_Health_Home_architecture.png", architecture.W, architecture.H, 3)

# ============================================================================ tables
t_corpus = eda.copy()
t_corpus.columns = ["Entity type", "Spans", "Distinct forms", "Notes containing", "Share %"]
t_corpus = t_corpus.merge(pred.rename(columns={"type": "Entity type", "spans": "Predicted spans (released)"})[["Entity type", "Predicted spans (released)"]])

t_cv = cv.copy()
t_cv.columns = ["Evaluation", "Model", "Precision", "Recall", "F1"]

t_per = per.copy()
t_per.columns = ["Entity type", "Precision", "Recall", "F1", "Support"]
t_per["Support"] = t_per["Support"].astype(int)

t_lc = lc.copy()
t_lc.columns = ["Training notes", "Training tokens", "Precision", "Recall", "F1"]

t_clu = csum.head(8)[["cluster", "size", "top_diagnoses", "top_medications"]].copy()
cut = lambda s, n=2: "; ".join(str(s).split("; ")[:n])
t_clu["top_diagnoses"] = t_clu.top_diagnoses.map(cut)
t_clu["top_medications"] = t_clu.top_medications.map(cut)
t_clu.columns = ["Cluster", "Notes", "Top predicted diagnoses (notes)", "Top predicted medications (notes)"]

t_sel = sel.sort_values(["silhouette"], ascending=False).head(6).copy()
t_sel["param"] = t_sel.apply(lambda r: f"k = {int(r.param)}" if r.algorithm != "louvain" else f"resolution {r.param:g}", axis=1)
t_sel.columns = ["Algorithm", "Parameter", "Clusters", "Silhouette", "Davies–Bouldin"]

t_rag = rag[["query_id", "query_text", "detected_concepts", "n_matched_notes", "n_partial_notes"]].copy()
t_rag["team"] = list(rag_t.set_index("query_id").loc[qids].n_matched_notes)
t_rag["query_text"] = t_rag.query_text.map(lambda s: s if len(s) <= 62 else s[:60] + "…")
t_rag["detected_concepts"] = t_rag.detected_concepts.str.replace(",", ", ")
t_rag.columns = ["ID", "Query (Bengali)", "Detected concepts", "All conditions", "Partial shown", "Team-only KB"]

# ============================================================================ NER example (released note)
nid = "MB-0003"
txt = tnotes.set_index("note_id").loc[nid, "note_text"]
sp = spans[spans.note_id == nid].sort_values("char_start")
LIMIT = 520
parts, pos = [], 0
for _, r in sp.iterrows():
    if r.char_start >= LIMIT:
        break
    parts.append(esc(txt[pos:r.char_start]))
    parts.append(f'<span class="ent e-{r.entity_type}">{esc(txt[r.char_start:r.char_end])}<sub>{r.entity_type.replace("NEGATION_UNCERTAINTY", "NEG")}</sub></span>')
    pos = r.char_end
end = min(LIMIT, len(txt))
end = txt.rfind("।", 0, end) + 1 or end
parts.append(esc(txt[pos:end]) + " …")
ner_example = "".join(parts)


# ============================================================================ example answers
def answer_block(qid, df, label, max_patients=3):
    r = df.set_index("query_id").loc[qid]
    lines_ = str(r.answer).split("\n")
    out, pat = [], 0
    for ln in lines_:
        if ln.startswith("আংশিক মিল"):
            break
        if ln.startswith("- "):
            if ln.startswith("- …"):
                continue
            pat += 1
            if pat > max_patients:
                continue
            out.append(f"<li>{esc(ln[2:])}</li>")
        else:
            out.append(f"<p>{esc(ln)}</p>")
    body = "".join(out).replace("</p><li>", "</p><ul><li>").replace("</li><p>", "</li></ul><p>")
    if "<li>" in body and not body.endswith("</p>"):
        body += "</ul>"
    extra = int(r.n_matched_notes) - min(int(r.n_matched_notes), max_patients) if int(r.n_matched_notes) > max_patients else 0
    if int(r.n_partial_notes):
        extra_p = f' and {int(r.n_partial_notes)} labelled partial matches'
    else:
        extra_p = ""
    more = f'<p class="muted">[{extra} further matching patients omitted here for space{extra_p}; they are listed in the full answer file.]</p>' if extra else (f'<p class="muted">[{int(r.n_partial_notes)} labelled partial matches omitted here; they are listed in the full answer file.]</p>' if extra_p else "")
    return (f'<div class="qa"><div class="q"><span class="qid">{qid}</span> {esc(r.query_text)}</div>'
            f'<div class="meta">{label} · detected concepts: <code>{esc(r.detected_concepts)}</code> · '
            f'all conditions met: {int(r.n_matched_notes)} · labelled partial matches: {int(r.n_partial_notes)}</div>'
            f'<div class="a">{body}{more}</div></div>')


examples = "".join([
    answer_block("q19", rag, "Default KB"),
    answer_block("q03", rag, "Default KB"),
    answer_block("q16", rag, "Default KB"),
    answer_block("q27", rag, "Default KB", max_patients=2),
])

# ============================================================================ appendix data
NB_SPEC = [
    (4, "Stage 1 · loading the team's annotated corpus", {}),
    (6, "Stage 1 · gold annotations of corpus notes (two of three shown)", {"md_limit": 2, "md_chars": 520}),
    (10, "Stage 1 · official validate.py on the corpus", {"out_lines": 12}),
    (12, "Stage 2 · deterministic tokenizer (same for annotation, training and inference)", {"out_lines": 12}),
    (19, "Stage 3 · 5-fold cross-validation, random and domain-held-out, with ablations (≈ 6 min run)", {}),
    (20, "Stage 3 · per-entity-type scores (domain-held-out)", {}),
    (25, "Stage 4 · train on all 232 notes, predict the 1,691 released notes", {}),
    (27, "Stage 4 · model output on unseen released notes (two of three shown)", {"md_limit": 2, "md_chars": 560}),
    (28, "Stage 4 · official validator on the prediction file", {}),
    (30, "Stage 5 · clustering: 42 configurations, selection by internal metrics", {}),
    (31, "Stage 5 · the selection curves as plotted in the notebook", {}),
    (38, "Stage 6 · RAG over the 30 released queries (the per-query table it prints is Table 7)", {"skip_html": True}),
    (40, "Stage 6 · a generated answer (first of four shown in the notebook)", {"md_limit": 1, "md_chars": 900}),
    (42, "Stage 7 · live query: default knowledge base", {"out_lines": 10}),
    (44, "Stage 7 · the same query, strict team-only knowledge base", {}),
    (46, "Stage 8 · reproducibility manifest", {"out_lines": 14}),
]
nb_html = proof.notebook_cells(NB_SPEC)
slides = proof.slide_images(DST / "slides")
slides_html = "".join(f'<figure class="slide"><img src="{proof.b64img(p)}"><figcaption>Slide {i}</figcaption></figure>'
                      for i, p in enumerate(slides, 1))
repro = (HERE / "sources" / "reproducibility_rerun_2026-12-08.log").read_text(encoding="utf-8").strip()
tests = (HERE / "sources" / "tests_2026-12-08.log").read_text(encoding="utf-8").strip()
v1 = (ROOT / "round1_deliverables" / "validation_report.txt").read_text(encoding="utf-8").strip().split("\n")
val1 = "\n".join(v1[:40]) + ("\n…" if len(v1) > 40 else "")
val2 = (OUT / "ner_predictions_validation_report.txt").read_text(encoding="utf-8").strip()
manifest_txt = "python " + manifest["python"] + " · seed " + str(manifest["seed"]) + "\n" + \
    "\n".join(f"{k:<16}{v}" for k, v in manifest["versions"].items()) + "\n\n" + \
    "\n".join(f"{v}  {k}" for k, v in manifest["output_md5"].items())

# ============================================================================ HTML
CSS = """
@page { size: A4; }
@page wide { size: A4 landscape; }
.wide { page: wide; break-before: page; break-after: page; }
.wide img { max-height: 138mm; width: auto; max-width: 100%; display: block; margin: 0 auto; }
table.breakable { break-inside: auto; } table.breakable tr { break-inside: avoid; }
table.perf td:nth-child(3) { white-space: nowrap; }
* { box-sizing: border-box; }
body { font-family: 'Noto Serif', 'Noto Serif Bengali', serif; font-size: 10.3pt; line-height: 1.47; color: #191919; margin: 0; }
h1, h2, h3, h4, .sans, table, figcaption, .meta, .kpi, .cover, code, .qa, .note-ex { font-family: 'Noto Sans', 'Noto Sans Bengali', sans-serif; }
h1 { font-size: 21pt; line-height: 1.2; margin: 0 0 6px; }
h2 { font-size: 14pt; margin: 22px 0 6px; padding-bottom: 3px; border-bottom: 2px solid #257de0; break-after: avoid; }
h3 { font-size: 11.3pt; margin: 14px 0 4px; break-after: avoid; }
p { margin: 5px 0 7px; text-align: justify; }
ul, ol { margin: 4px 0 8px; padding-left: 20px; } li { margin: 2px 0; }
code { font-size: 8.8pt; background: #f2f4f7; padding: 0 3px; border-radius: 3px; }
table { border-collapse: collapse; width: 100%; font-size: 8.6pt; margin: 6px 0 4px; break-inside: avoid; }
th { background: #eef3fb; text-align: left; padding: 4px 6px; border-bottom: 1.5px solid #257de0; }
td { padding: 3px 6px; border-bottom: 1px solid #e3e3e3; vertical-align: top; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
td.bn { font-family: 'Noto Sans Bengali', 'Noto Sans', sans-serif; }
.tcap { font-family: 'Noto Sans', sans-serif; font-size: 8.8pt; color: #444; margin: 8px 0 2px; font-weight: bold; break-after: avoid; }
figure { margin: 10px 0 12px; break-inside: avoid; text-align: center; }
figure svg { max-width: 100%; height: auto; border: 1px solid #ececec; border-radius: 6px; }
figcaption { font-size: 8.8pt; color: #444; text-align: left; margin-top: 4px; }
.cover { border: 1px solid #d9e4f5; background: linear-gradient(180deg,#f4f8fe,#ffffff); border-radius: 10px; padding: 18px 22px; margin-bottom: 12px; }
.cover .comp { color: #257de0; font-weight: bold; font-size: 10pt; letter-spacing: .3px; }
.cover .sub { color: #444; font-size: 11pt; margin: 2px 0 12px; }
.idtab td { font-size: 10pt; border: none; padding: 3px 8px 3px 0; } .idtab td:first-child { color: #5b5b5b; width: 130px; }
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin: 10px 0 4px; }
.kpi { border: 1px solid #e3e3e3; border-radius: 8px; padding: 8px 10px; break-inside: avoid; }
.kpi .v { font-size: 15pt; font-weight: bold; color: #191919; } .kpi .l { font-size: 8.3pt; color: #5b5b5b; line-height: 1.3; }
.kpi .s { font-size: 8pt; color: #257de0; font-weight: bold; text-transform: uppercase; letter-spacing: .4px; }
.callout { border-left: 4px solid #f47230; background: #fff7f2; padding: 7px 12px; margin: 8px 0; font-size: 9.6pt; break-inside: avoid; }
.callout.blue { border-color: #257de0; background: #f3f8fe; }
.muted { color: #5b5b5b; }
.note-ex { font-family: 'Noto Sans Bengali', 'Noto Sans', sans-serif; font-size: 10pt; line-height: 2.25; border: 1px solid #e3e3e3; border-radius: 8px; padding: 8px 12px; break-inside: avoid; }
.ent { padding: 1px 3px; border-radius: 4px; border-bottom: 2px solid; }
.ent sub { font-family: 'Noto Sans', sans-serif; font-size: 6.3pt; font-weight: bold; margin-left: 2px; vertical-align: -1px; }
.e-DIAGNOSIS { background: #fde3e3; border-color: #ec4647; } .e-SYMPTOM { background: #fdebdf; border-color: #f47230; }
.e-MEDICATION { background: #e1eefc; border-color: #257de0; } .e-DOSAGE { background: #ece8fc; border-color: #6a4ce2; }
.e-TEST { background: #dcf5ee; border-color: #00b894; } .e-TEST_RESULT { background: #e2f3e5; border-color: #008a17; }
.e-BODY_SITE { background: #fdf0d6; border-color: #f2a600; } .e-PROCEDURE { background: #fde6ef; border-color: #ee7fac; }
.e-TEMPORAL { background: #eeeeee; border-color: #777; } .e-NEGATION_UNCERTAINTY { background: #ffffff; border-color: #191919; }
.qa { border: 1px solid #e3e3e3; border-radius: 8px; padding: 8px 12px; margin: 8px 0; break-inside: avoid; font-size: 9pt; }
.qa .q { font-family: 'Noto Sans Bengali', 'Noto Sans', sans-serif; font-weight: bold; font-size: 10pt; }
.qa .qid { display: inline-block; background: #257de0; color: #fff; border-radius: 4px; padding: 0 6px; font-family: 'Noto Sans'; margin-right: 4px; }
.qa .meta { color: #5b5b5b; font-size: 8.3pt; margin: 2px 0 4px; }
.qa .a { font-family: 'Noto Sans Bengali', 'Noto Sans', sans-serif; line-height: 1.6; }
.qa .a p { margin: 2px 0; text-align: left; } .qa ul { margin: 2px 0; }
.arch img { width: 100%; border: 1px solid #ececec; border-radius: 6px; }
.pb { break-before: page; }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.small { font-size: 8.8pt; }
.nbcell { border: 1px solid #e3e3e3; border-radius: 8px; margin: 8px 0 10px; padding: 6px 10px 8px; break-inside: avoid; }
.nbcap { font-family: 'Noto Sans', sans-serif; font-weight: bold; font-size: 9pt; color: #257de0; margin-bottom: 3px; }
.nbin, .nbout { display: grid; grid-template-columns: 52px 1fr; gap: 4px; }
.prompt { font-family: 'JetBrains Mono', monospace; font-size: 7.6pt; color: #257de0; padding-top: 5px; } .prompt.out { color: #e0631f; }
.nbin pre { background: #f6f8fa; border: 1px solid #e8ebef; }
pre { font-family: 'JetBrains Mono', 'Noto Sans Bengali', monospace; font-size: 7.6pt; line-height: 1.45; margin: 2px 0; padding: 5px 7px; border-radius: 5px; white-space: pre-wrap; word-break: break-word; }
pre.nbstream { background: #ffffff; border: 1px dashed #e3e3e3; }
.nbhtml table { font-size: 7.4pt; width: auto; max-width: 100%; } .nbhtml th, .nbhtml td { padding: 2px 5px; border-bottom: 1px solid #e8e8e8; text-align: right; }
.nbhtml td { font-family: 'Noto Sans', 'Noto Sans Bengali', sans-serif; }
.nbmd { font-family: 'Noto Sans Bengali', 'Noto Sans', sans-serif; font-size: 8.8pt; line-height: 2.0; padding: 2px 4px; }
.nbmd .ent sub { font-size: 5.8pt; }
img.nbimg { max-width: 92%; border: 1px solid #eee; border-radius: 4px; }
.slidepages { page: wide; break-before: page; break-after: page; }
.slides { display: grid; grid-template-columns: 1fr 1fr; gap: 6px 14px; }
figure.slide { break-inside: avoid; } figure.slide img { max-height: 76mm; width: auto !important; max-width: 100%; }
figure.slide { margin: 0; } figure.slide img { width: 100%; border: 1px solid #d0d0d0; border-radius: 3px; }
figure.slide figcaption { text-align: center; font-size: 8pt; margin-top: 1px; }
pre.log { background: #10161f; color: #e6edf3; font-size: 7.3pt; break-inside: auto; }
"""

kpis = [
    ("Data", "232 notes", "12,060 tokens · 2,899 gold spans · 10 types · validate.py PASS"),
    ("NER", f"F1 {full_d.f1:.3f}", f"domain-held-out 5-fold CV (P {full_d.precision:.3f} / R {full_d.recall:.3f}); random 5-fold F1 {full_r.f1:.3f}"),
    ("Clustering", f"Sil. {sil:.3f}", f"Davies–Bouldin {dbi:.3f} · Ward, 90 clusters on 1,691 released notes"),
    ("RAG", f"{n_def_hit} / 30", f"queries with ≥1 note meeting all conditions; {n_def_any}/30 answered with cited evidence"),
]
kpi_html = "".join(f'<div class="kpi"><div class="s">{a}</div><div class="v">{b}</div><div class="l">{c}</div></div>' for a, b, c in kpis)

html_doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>MedBhasha — Team {TEAM} — Final report</title>
<style>{CSS}</style></head><body>

<div class="cover">
<div class="comp">COMSYS HACKATHON-8 · MEDBHASHA · FINAL REPORT FOR THE ORGANISERS' REPORT AND PAPER</div>
<h1>An offline, deterministic Bengali clinical NLP pipeline: annotate → NER → cluster → retrieve</h1>
<div class="sub">Lexicon-augmented, section-aware CRF; entity-only phenotype clustering selected by internal metrics; and grounded, citation-bearing extractive question answering</div>
<table class="idtab">
<tr><td>Team name</td><td><b>{TEAM}</b></td></tr>
<tr><td>Institution</td><td>{INSTITUTION}</td></tr>
<tr><td>Team members</td><td>{"<br>".join(MEMBERS)}</td></tr>
<tr><td>Result</td><td>1st place, COMSYS Hackathon-8 (MedBhasha)</td></tr>
<tr><td>Report date</td><td>December 2026</td></tr>
</table>
</div>

<h2>Summary</h2>
<p>We built a complete Bengali clinical NLP system that runs <b>offline, on a CPU, in about six minutes, and gives byte-identical results on every run</b>.
It starts from our own annotated corpus of synthetic Bengali clinical notes. We grew this corpus from 40 notes (612 tokens) in Round 1 to <b>232 notes (12,060 tokens, 2,899 entity spans)</b>.
The pipeline then has three stages: (1) a linear-chain <b>CRF</b> tagger for all ten entity types, using a bilingual gazetteer and note-section features;
(2) <b>unsupervised phenotype clustering</b> of the 1,691 released notes, built only from predicted entities and selected only by internal metrics; and
(3) a <b>retrieval-augmented question-answering</b> stage that answers Bengali queries with extractive answers in which every claim cites its source note.
No pretrained model, embedding, LLM or external API is used at run time.</p>
<div class="kpis">{kpi_html}</div>
<p class="small muted">All metrics come from our own cross-validation and internal indices, computed on the team's data and outputs. They are not the organisers' hidden-test scores.
Because our training data are synthetic, the cross-validated NER scores are an <i>upper bound</i> for real clinical text (Section 8).</p>

<section class="wide"><h2 style="margin-top:0">1. Workflow overview</h2>
<p>Figure 1 shows the full pipeline, from note authoring to the final cited answer. The same deterministic tokenizer is used for annotation, training and inference.
The NER model is trained only on our gold annotations. The released notes are used only as unlabelled input: the trained model tags them, and their predicted entities feed both the clustering stage and the retrieval knowledge base.</p>
<figure class="arch"><img src="MedBhasha_JUSL_Health_Home_architecture.png" alt="Architecture diagram">
<figcaption><b>Figure 1.</b> Architecture and workflow of the MedBhasha pipeline, from input notes to final answers (also supplied separately as high-resolution PNG and SVG).</figcaption></figure></section>

<h2>2. Data collection and annotation</h2>
<h3>2.1 Source and collection</h3>
<p>All 232 notes are <b>synthetic clinical notes generated by our team</b>, which is an approved source category in the competition rules. The notes were produced in batches with an LLM prompted to imitate Bengali clinical documentation, and each batch was saved as a text file and merged by a build script.
No note comes from a real patient, a hospital record, an EHR export, a published case or web text, and no external dataset was used.
We kept the 40 Round-1 notes (<code>n001–n040</code>) and corrected 8 inconsistent tags in them, with every change logged.
We then added <b>192 new notes</b> (<code>n041–n232</code>) in nine themed batches. These cover 23 specialties (the largest are Respiratory 30, Gastroenterology 27, Cardiology 26 and Dermatology 23) and deliberately mix four registers:
long structured outpatient notes, admission/discharge summaries, shorthand notes (<code>C/O … O/E … Dx … Rx … Adv … F/U</code>) and very short informal first-person notes.
To match the genre of the Round-2 release, we studied the <i>format</i> of a few released notes (their section headers and shorthand), but we did not copy, annotate or train on any released text.
The maximum character-5-gram Jaccard similarity between any of our notes and any released note is <b>0.28</b>, and a unit test enforces this.</p>

<h3>2.2 Annotation method</h3>
<ul>
<li><b>Inline span markup.</b> Each note and its entity spans were written together as inline markup, for example <span class="bn">{{DX|ডায়াবেটিস}}</span> or <span class="bn">{{MED|মেটফরমিন}} {{DOS|৫০০ মি.গ্রা. দিনে ২ বার}}</span>. The annotation was LLM-assisted; no rule-based tagger or pretrained NER model was used to create labels.</li>
<li><b>Deterministic projection to BIO.</b> A script strips the markup, tokenises the text with the same tokenizer later used on the test notes, and projects spans to B-/I-/O tags. It <i>fails</i> on any span that cuts a token, overlaps another span, or contains punctuation.</li>
<li><b>Written conventions (C1–C15).</b> We wrote down every decision the schema left open and applied it consistently, using the organisers' worked example as the tie-breaker. Examples: dosage form belongs inside MEDICATION; strength, frequency and route form one DOSAGE span; units stay inside TEST_RESULT; an organ is split from the symptom it carries (<span class="bn">{{BODY|পেটে}} {{SX|ব্যথা}}</span>) except in lexicalised idioms (<span class="bn">মাথা ঘোরা</span>); NEGATION_UNCERTAINTY tags only the marker word.</li>
<li><b>Quality gates.</b> We ran the official <code>validate.py</code> after every batch; on the final corpus it reports <b>PASS with 0 errors and 0 warnings</b>. We also checked for exact duplicates (none) and near-duplicates (maximum pairwise 4-gram Jaccard 0.45), and audited surface forms that had been given different types.</li>
<li><b>EDA used as annotation QA.</b> The EDA showed a split-versus-merged inconsistency for "organ + symptom" phrases. Fixing it in favour of the worked example raised BODY_SITE F1 by about 9 points under domain hold-out in our development runs.</li>
<li><b>Limits we disclose.</b> No clinician reviewed the annotations, and there was no second annotator, so inter-annotator agreement could not be measured.</li>
</ul>

<h3>2.3 Corpus statistics</h3>
<p class="tcap">Table 1. Entity spans in our gold corpus (232 notes, 12,060 tokens; mean 52 tokens per note, range 9–103) and in the NER predictions on the 1,691 released notes (mean ≈ 131 tokens per note).</p>
{table(t_corpus, fmt={"Share %": "{:.1f}"})}
{figs["dist"]}
{figs["len"]}

<h2 class="pb">3. Stage 1 — Named-entity recognition</h2>
<h3>3.1 Model and features</h3>
<p>We use a <b>linear-chain Conditional Random Field</b> (CRFsuite via <code>sklearn-crfsuite</code>; L-BFGS, c1 = c2 = 0.05, 200 iterations, all transitions allowed). We chose a CRF deliberately.
With about 12 k labelled tokens a neural encoder over-fits. Pretrained Bengali encoders and LLM few-shot tagging would also break the offline, exactly reproducible, no-external-API setting.
A CRF trains in seconds and gives bit-for-bit identical output on every run. Each token gets the following features:</p>
<ul>
<li><b>Lexical and morphological:</b> the normalised word, 1–4-character prefixes and suffixes (which carry Bengali case endings and drug or disease morphology), orthographic shape (Bengali/Latin/digit, <code>/ . % -</code>), word length, a ±2-token context window and bigrams.</li>
<li><b>Gazetteer marks:</b> a hand-written bilingual lexicon of <b>762 terms</b> (drugs, diseases, symptoms, tests, body sites, procedures, negation and dosage words) written from general clinical knowledge, not mined from the release. Matching is longest-match and spelling-normalised (hasanta removal, ড়/য় composition, case-ending stripping). The lexicon supplies B/I <i>features</i>, not hard rules, so the CRF learns how far to trust it.</li>
<li><b>Note-section context:</b> the nearest preceding header (<span class="bn">নির্ণয়:</span>, <span class="bn">ব্যবস্থাপত্র:</span>, <span class="bn">ভাইটাল সাইন:</span>, <code>C/O</code>, <code>Dx</code>, <code>Rx</code>, <code>Adv</code>, <code>F/U</code> …) is mapped to one of <b>11 section groups</b> (COMPLAINT, HISTORY, VITAL, EXAM, INVEST, DIAG, TREAT, ADVICE, FOLLOW …). We also use the distance from the header and conjunctions of the section with word, suffix, shape and gazetteer features.</li>
<li><b>Post-processing:</b> punctuation is always tagged O, and an orphan <code>I-X</code> becomes <code>B-X</code>, so the output is always valid BIO. The prediction file passes the official validator.</li>
</ul>

<h3>3.2 Evaluation protocol and results</h3>
<p>We report entity-level micro precision, recall and F1 with <code>seqeval</code>, which requires an exact span <i>and</i> type match. We use two 5-fold cross-validation schemes on our corpus.
In <b>random by-note</b> folds, notes are split at random. In <b>domain-held-out</b> folds, all notes of a clinical specialty are held out together, so the model never sees, for example, a dermatology note when it predicts on dermatology.
The domain-held-out scheme is the more realistic proxy for a hidden test set that contains unseen diseases and drugs.</p>
<p class="tcap">Table 2. NER cross-validation and ablation (entity-level, micro-averaged over 2,899 gold spans).</p>
{table(t_cv, fmt={"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}"})}
{figs["abl"]}
<div class="callout blue"><b>Reading the ablation.</b> The gazetteer is the most useful component: it adds <b>+4.7 F1</b> under domain hold-out (0.814 → 0.861) and +2.9 under random folds, because it lets the model recognise drug and disease names it never saw in training.
Section context adds little on our corpus (+0.4), because many of our notes are short or unstructured. We expect it to matter more on the structured released notes.</div>
<p class="tcap">Table 3. Per-type scores, domain-held-out 5-fold cross-validation.</p>
{table(t_per, fmt={"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}"})}
{figs["per"]}
<p class="tcap">Table 4. Learning curve (fixed 40-note hold-out).</p>
{table(t_lc, fmt={"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}"})}
{figs["lc"]}

<h3>3.3 Error analysis</h3>
<ul>
<li><b>BODY_SITE (F1 0.752) and SYMPTOM (0.780)</b> are the weakest types and also the most sensitive to conventions (where does the site end and the symptom begin?). Many of their errors are boundary errors, which exact-match scoring counts as full misses.</li>
<li><b>TEST_RESULT</b> is weaker than TEST, because qualitative results (<span class="bn">সামান্য বেশি</span>, <span class="bn">প্রসারিত</span>) are open-ended and often unseen in training.</li>
<li>The CRF is conservative on unseen words, so unseen phrasing in shorthand complaints (<span class="bn">C/O: রক্তে চর্বি বেশি ধরা পড়েছে</span>) is sometimes left untagged.</li>
</ul>

<h3>3.4 Predictions on the released notes</h3>
<p>The model tagged all 1,691 released notes, producing <b>37,619 entity spans</b> (22.2 per note, compared with 12.5 per note in our corpus). We deliver them in three forms: a strict <code>note_id, token, tag</code> BIO file that passes the official validator, character-offset spans, and JSONL.
The example below shows the system's output on the opening sentences of a released shorthand note, without any manual correction.</p>
<div class="note-ex"><b class="sans">{nid}</b> &nbsp; {ner_example}</div>
<p class="small muted" style="margin-top:4px">Colour key: DIAGNOSIS · SYMPTOM · MEDICATION · DOSAGE · TEST · TEST_RESULT · BODY_SITE · PROCEDURE · TEMPORAL · NEG. Labels are printed beside each span, so the colours are not the only cue.</p>

<h2 class="pb">4. Stage 2 — Unsupervised phenotype clustering</h2>
<h3>4.1 Features: entities only</h3>
<p>Each of the 1,691 released notes is represented <b>only by the entities our NER model predicted for it</b>, never by its id, its position in the file or any label. The representation has two views:</p>
<ul>
<li><b>View A — diagnosis strings:</b> the note's predicted DIAGNOSIS mentions, lightly stemmed, as <b>character 2–4-gram TF-IDF</b> (sublinear tf, min_df = 2). Character n-grams make inflected and transliterated variants land close together: <span class="bn">আর্টিকারিয়া</span> ≈ <span class="bn">তীব্র আর্টিকারিয়া</span> ≈ <span class="bn">আমবাত (আর্টিকারিয়া)</span>.</li>
<li><b>View B — entity co-occurrence:</b> a typed bag of DIAGNOSIS, SYMPTOM, MEDICATION, TEST, PROCEDURE and BODY_SITE phrases and their constituent words (for example <code>MEDICATION_মেটফর্মিন</code>), as <b>word-level TF-IDF</b>. DOSAGE, TEMPORAL, TEST_RESULT and NEGATION are dropped because they carry numbers and boilerplate, not phenotype.</li>
<li>Each view is L2-normalised, weighted 1 : 1 and concatenated. The result is reduced to <b>64 dimensions with truncated SVD</b> and L2-normalised again, so Euclidean geometry matches cosine similarity.</li>
</ul>
<h3>4.2 Algorithms and label-free model selection</h3>
<p>We compared <b>{n_cfg} configurations</b>: k-means (k = 20…200, n_init = 10), Ward agglomerative clustering (k = 20…200), and Louvain community detection on a symmetric cosine 10-nearest-neighbour graph (resolutions 0.5, 1, 2 and 4).
We selected the configuration with the highest <b>silhouette</b> (cosine), breaking ties by the lowest <b>Davies–Bouldin</b> index. No phenotype labels or proxy labels were used in selection.</p>
<p class="tcap">Table 5. Best candidates by silhouette (full grid in <code>outputs/cluster_selection.csv</code>).</p>
{table(t_sel, fmt={"Silhouette": "{:.3f}", "Davies–Bouldin": "{:.3f}"})}
{figs["sil"]}{figs["dbi"]}
<div class="callout blue"><b>Result.</b> Ward clustering with <b>90 clusters</b>: silhouette <b>{sil:.3f}</b>, Davies–Bouldin <b>{dbi:.3f}</b>. Cluster sizes range from 5 to 43 notes (median 17).
The silhouette curve rises steeply up to 80–90 clusters and then flattens. Louvain, a different family of methods, independently finds 59–76 communities. Both results suggest the release contains roughly 60–90 distinct condition groups.</div>
<p><b>Sanity check (not a score).</b> 1,315 notes print their own diagnosis line. Against these regex-extracted strings (203 distinct values), our clusters reach NMI = {ccfg["proxy_check"]["NMI"]:.3f} and ARI = {ccfg["proxy_check"]["ARI"]:.3f}.
These strings are not the hidden gold and are much finer-grained than phenotype labels, and the check is partly circular, so we use it only to show that the structure is not arbitrary.</p>
{figs["map"]}
{figs["clus"]}
<p class="tcap">Table 6. Profiles of the largest clusters (counts = number of notes in the cluster that mention the entity).</p>
{table(t_clu, bengali_cols=("Top predicted diagnoses (notes)", "Top predicted medications (notes)"))}
<p><b>Relationship analysis.</b> On the same NER output we computed diagnosis → medication and diagnosis → symptom associations from within-note co-occurrence, using lift and PMI. For example, the pairs <span class="bn">মেলাজমা</span> → <span class="bn">ভিটামিন সি সিরাম</span> (8 notes, lift 168.8) and <span class="bn">হাঁটুর বাত</span> → <span class="bn">গ্লুকোসামিন ও কনড্রয়েটিন সালফেট</span> (6 notes, lift 160.8) are among the strongest; the full tables are in <code>outputs/test_diagnosis_*_pairs.csv</code>.</p>
{figs["dxmed"]}
{figs["cooc"]}

<h2 class="pb">5. Stage 3 — Retrieval-augmented question answering</h2>
<h3>5.1 Knowledge base</h3>
<p>Every note becomes an index entry with (a) normalised word keys, (b) the clinical concepts it mentions, each with its clause polarity, (c) age and sex parsed from the note header, (d) the concepts that appear in its diagnosis section, and (e) its entity spans: gold spans for our notes and <i>predicted</i> spans for the released notes.
The rules say to retrieve from "the team's own annotated corpus", but the queries ask about <i>patients</i> who exist only in the released notes. We therefore ship two variants.
The <b>default</b> knowledge base contains our 232 notes plus the 1,691 released notes annotated by our own NER. The <b>strict</b> variant contains only our 232 notes. Switching between them is a single argument.</p>
<h3>5.2 Retrieval method</h3>
<ol>
<li><b>Bengali normalisation.</b> A spelling skeleton drops hasanta, collapses ি/ী, ু/ূ, ণ/ন and শ/ষ/স, and maps <span class="bn">অ্যা</span>→<span class="bn">এ</span>. This is followed by light suffix stemming, so <span class="bn">মেটফর্মিন</span> = <span class="bn">মেটফরমিন</span> and <span class="bn">ডায়াবেটিসের</span> = <span class="bn">ডায়াবেটিস</span>.</li>
<li><b>Concept table</b> (73 concepts, 411 surface variants). It holds bilingual synonyms, abbreviations (T2DM, NS1, PPI, SSRI, UTI, BPH …) and drug classes (SSRI → <span class="bn">এসসিটালোপ্রাম, সার্ট্রালিন</span> …). Multi-word concepts also match order-free inside a window (<span class="bn">রাতে বেশি চুলকানি</span> ≈ <span class="bn">রাতে চুলকানি</span>).</li>
<li><b>Polarity-aware matching.</b> Concepts are detected per clause. A negated mention (<span class="bn">ডায়াবেটিস নেই</span>) or a family-history mention (<span class="bn">মায়ের ডায়াবেটিস</span>) does not count for the patient, unless the query itself asks for the negation (<span class="bn">অ্যান্টিবায়োটিকের প্রয়োজন নেই</span>).</li>
<li><b>Constraints.</b> The parser extracts child, elderly and sex constraints, plus numeric thresholds such as <span class="bn">HbA1c ৯-এর বেশি</span>, which is checked against the value written in the note.</li>
<li><b>Hybrid score</b> = 0.55 × concept coverage + 0.25 × IDF-weighted coverage of the remaining query terms + 0.20 × normalised BM25 (k1 = 1.5, b = 0.75).
A note gets +0.10 when the queried disease sits in its diagnosis section, meaning the note is <i>about</i> that disease rather than mentioning it in the history. The score is multiplied by 0.3 for each violated constraint. Queries without known concepts fall back to term coverage plus BM25.</li>
<li><b>Answer-set selection.</b> Notes that meet <i>every</i> condition come first. If fewer than three do, the closest partial matches are added and labelled with the condition they miss.</li>
</ol>
<h3>5.3 Grounded answer generation</h3>
<p>No generative model is used, so the answers are <b>grounded by construction</b>. Each Bengali answer is assembled from templates, entity strings and verbatim sentence fragments from the retrieved notes, and every claim carries a <code>[note-id]</code> citation.
Depending on the query intent, an answer contains a count, an aggregated list (drugs, symptoms, findings or treatments, each with its number of notes), and per-patient lines (age, sex, diagnosis, drugs with dosage, and a quoted evidence excerpt «…»).
If no note satisfies the query, the system says so instead of guessing.</p>

<h3>5.4 Results on the 30 released queries</h3>
<p>No gold answers were available to us, so we did not compute retrieval accuracy. Instead we report coverage and show answers, which a reader can verify against the cited notes.
With the default knowledge base, <b>{n_def_hit}/30</b> queries have at least one note meeting all conditions, and all <b>{n_def_any}/30</b> return cited evidence. With the strict team-only knowledge base, {n_team_hit}/30 queries have a full match and {n_team_any}/30 return evidence.
We also tested five queries that were not in the released set (for example hypothyroidism with levothyroxine, and anaemia in pregnancy). For these, unknown concepts fall back to BM25 with fuzzy stems, and all five returned matching notes.</p>
<p class="tcap">Table 7. Per-query summary (default KB; the last column is the strict team-only KB).</p>
{table(t_rag, bengali_cols=("Query (Bengali)",), breakable=True)}
{figs["rag"]}

<h3>5.5 Example answers (verbatim system output)</h3>
<p>The four answers below are copied from <code>outputs/rag_answers.md</code>, shortened only by omitting some per-patient lines. They show a numeric constraint (q19), a descriptive query (q03), a five-condition conjunction (q16), and a query answered with an aggregated treatment list (q27).</p>
{examples}

<h2 class="pb">6. Noteworthy innovations and unique aspects</h2>
<ol>
<li><b>Data-centric scaling, with measured gains.</b> Growing the corpus 20-fold (612 → 12,060 tokens) to target rare types took held-out F1 from 0.81 to 0.90 on the learning curve. We also used EDA as an annotation QA tool: it exposed the organ/symptom split inconsistency, and fixing it gained about 9 BODY_SITE F1 points.</li>
<li><b>Knowledge enters the CRF as soft features, not rules.</b> The spelling-normalised bilingual gazetteer and the 11-group section context (Bengali headers and English shorthand such as C/O, Dx, Rx) are features the CRF learns to weight. The gazetteer is worth +4.7 F1 on unseen clinical domains.</li>
<li><b>A realistic evaluation protocol.</b> Besides random folds, we report domain-held-out cross-validation, where whole specialties are unseen. This better reflects how the model will behave on unseen diseases and drugs.</li>
<li><b>Clustering features designed for Bengali.</b> Character n-grams over diagnosis strings absorb inflection and transliteration variation, and a typed entity bag captures the co-occurrence of symptoms, drugs and tests.</li>
<li><b>Fully label-free model selection.</b> We searched 42 configurations across three families of algorithms, chose by silhouette with Davies–Bouldin as tie-break, and checked the cluster granularity against an independent graph method (Louvain).</li>
<li><b>Clinically aware retrieval.</b> Matching respects clause-level polarity and excludes family-history mentions. Numeric lab thresholds are checked against the value in the note, demographic constraints are enforced, and notes whose diagnosis section names the queried disease are ranked higher.</li>
<li><b>Grounded by construction, with honest degradation.</b> Answers are extractive and cite every claim. When a full match is missing, partial matches are labelled with the missing condition, and when nothing matches the system says so instead of guessing.</li>
<li><b>Exact reproducibility.</b> All randomness is seeded (42) and library versions are pinned. Every output file is MD5-hashed in a manifest, and a script re-runs the whole pipeline under a different <code>PYTHONHASHSEED</code> to verify that all 27 outputs are byte-identical. We repeated this check for this report and it passed.</li>
<li><b>Transparent compliance.</b> We disclose our data-generation and annotation method, ship both readings of the ambiguous RAG corpus rule, and state that our scores are upper bounds.</li>
</ol>

<h2>7. Performance summary</h2>
<p class="tcap">Table 8. Headline metrics (all computed by the team on its own data and outputs).</p>
<table class="perf"><thead><tr><th>Stage</th><th>Metric</th><th>Value</th><th>Protocol</th></tr></thead><tbody>
<tr><td>Data</td><td>Notes / tokens / gold spans</td><td class="num">232 / 12,060 / 2,899</td><td>official validate.py: PASS (0 errors, 0 warnings)</td></tr>
<tr><td>NER</td><td>Precision / Recall / F1</td><td class="num">{full_d.precision:.3f} / {full_d.recall:.3f} / {full_d.f1:.3f}</td><td>domain-held-out 5-fold CV, exact span + type (seqeval)</td></tr>
<tr><td>NER</td><td>Precision / Recall / F1</td><td class="num">{full_r.precision:.3f} / {full_r.recall:.3f} / {full_r.f1:.3f}</td><td>random 5-fold CV by note</td></tr>
<tr><td>NER</td><td>Macro-F1 over 10 types</td><td class="num">{per_i.loc["macro avg", "f1-score"]:.3f}</td><td>domain-held-out 5-fold CV</td></tr>
<tr><td>NER</td><td>Spans predicted on release</td><td class="num">37,619</td><td>1,691 / 1,691 notes; BIO file validated</td></tr>
<tr><td>Clustering</td><td>Silhouette (cosine)</td><td class="num">{sil:.3f}</td><td>Ward, 90 clusters, 1,691 notes, 64-d SVD space</td></tr>
<tr><td>Clustering</td><td>Davies–Bouldin index</td><td class="num">{dbi:.3f}</td><td>same solution (lower is better)</td></tr>
<tr><td>Clustering</td><td>NMI / ARI vs. note's own diagnosis line</td><td class="num">{ccfg["proxy_check"]["NMI"]:.3f} / {ccfg["proxy_check"]["ARI"]:.3f}</td><td>sanity check only, 1,315 notes; not hidden gold</td></tr>
<tr><td>RAG</td><td>Queries with ≥1 all-condition match</td><td class="num">{n_def_hit} / 30</td><td>default KB; strict team-only KB: {n_team_hit} / 30</td></tr>
<tr><td>Runtime</td><td>End-to-end run</td><td class="num">≈ 6 min</td><td>CPU only, offline; 27 outputs byte-identical across runs</td></tr>
</tbody></table>

<h2>8. Limitations</h2>
<ul>
<li><b>Synthetic, unreviewed data.</b> The notes are synthetic and LLM-assisted, and the annotations were neither reviewed by a clinician nor double-annotated. Cross-validated scores therefore measure consistency with our own conventions and are an upper bound for real clinical text.</li>
<li><b>Convention mismatch.</b> If the hidden gold uses other span conventions (for example bare numbers without units in TEST_RESULT, or organ and symptom merged into one span), exact-match scores will drop, mostly for BODY_SITE and SYMPTOM boundaries.</li>
<li><b>Model capacity.</b> A CRF cannot use cross-sentence context or pretrained knowledge. If offline weights were permitted, a natural next step is a Bengali transformer token classifier ensembled with the CRF.</li>
<li><b>Clustering granularity.</b> The number of clusters is inferred from internal metrics; the granularity of the organisers' phenotype labels is unknown to us.</li>
<li><b>RAG.</b> Answers are extractive templates (verifiable but not fluent prose). They inherit NER errors on the released notes; for example, in q22 the negated word <span class="bn">অ্যান্টিবায়োটিকের</span> appears in a drug list, although the quoted evidence shows the advice. The concept table is hand-written. No clinician evaluated answer usefulness.</li>
</ul>

<h2>9. Tools, resources and reproducibility</h2>
<p class="small"><b>Libraries:</b> Python 3.13 with NumPy {manifest["versions"]["numpy"]}, pandas {manifest["versions"]["pandas"]}, SciPy {manifest["versions"]["scipy"]}, scikit-learn {manifest["versions"]["scikit-learn"]}, sklearn-crfsuite {manifest["versions"]["sklearn-crfsuite"]} (python-crfsuite {manifest["versions"]["python-crfsuite"]}), seqeval {manifest["versions"]["seqeval"]}, NetworkX {manifest["versions"]["networkx"]} and Matplotlib {manifest["versions"]["matplotlib"]}.
<b>Pretrained models / external APIs at run time:</b> none. <b>Organiser resources used unchanged:</b> entity schema v1.0, annotation guidelines, worked example, <code>validate.py</code>, Round-2 test notes and queries.
<b>Reproduction:</b> <code>python scripts/run_pipeline.py</code> (or "Run All" in <code>MedBhasha_Pipeline.ipynb</code>) regenerates every output, and <code>python scripts/check_reproducibility.py</code> verifies the hashes.
<b>Corpus licence:</b> the team consents to release of the corpus under CC-BY-4.0, as stated in the competition rules.</p>

<h2 class="pb">Appendix A. Proof of work</h2>
<p>This appendix shows the work itself, not only its results: (A.1) cells from the team's executed demonstration notebook, with the outputs saved at run time; (A.2) the 16 slides presented at the grand finale; and (A.3) the verification logs.
The notebook and slides are reproduced unchanged from the team's files (<code>final_report/sources/</code>). Long outputs are shortened where marked.</p>
<h3>A.1 Executed notebook (MedBhasha_Demo.ipynb): code and saved outputs</h3>
{nb_html}
<section class="slidepages"><h3 style="margin-top:0">A.2 Grand-finale presentation (16 slides)</h3>
<p class="small muted" style="margin:0 0 4px">Rendered from <code>JUSL_Health_Home_MedBhasha_Finale.pptx</code>. Every figure on the slides comes from the same pipeline outputs as this report.</p>
<div class="slides">{slides_html}</div></section>
<h3>A.3 Verification logs</h3>
<p class="tcap">Full pipeline re-run for this report (8 December 2026) under a different <code>PYTHONHASHSEED</code>, compared file by file with the committed MD5 manifest</p>
<pre class="log">$ python scripts/check_reproducibility.py
{esc(repro)}</pre>
<p class="tcap">Unit / sanity tests (<code>python tests/test_basics.py</code>)</p>
<pre class="log">{esc(tests)}</pre>
<p class="tcap">Official validator on the gold corpus (<code>round1_deliverables/validation_report.txt</code>, excerpt)</p>
<pre class="log">{esc(val1)}</pre>
<p class="tcap">Official validator on the NER predictions for the 1,691 released notes (<code>outputs/ner_predictions_validation_report.txt</code>)</p>
<pre class="log">{esc(val2)}</pre>
<p class="tcap">Run manifest (<code>outputs/run_manifest.json</code>): environment and MD5 hash of every output file</p>
<pre class="log">{esc(manifest_txt)}</pre>
<p class="small muted">Prepared by Team {TEAM} for the COMSYS Hackathon-8 final report and accompanying publication. All figures and tables were generated from the team's hash-verified pipeline outputs.</p>
</body></html>"""

_n = iter(range(1, 100))
html_doc = re.sub(r"<b>Figure \d+\.</b>", lambda m: f"<b>Figure {next(_n)}.</b>", html_doc)
report_html = DST / "_report.html"
report_html.write_text(html_doc, encoding="utf-8")
pdf = DST / "MedBhasha_JUSL_Health_Home_Final_Report.pdf"
node("pdf", report_html, pdf)
print("wrote", pdf)
print("wrote", DST / "MedBhasha_JUSL_Health_Home_architecture.png")
print("wrote", DST / "MedBhasha_JUSL_Health_Home_architecture.svg")
