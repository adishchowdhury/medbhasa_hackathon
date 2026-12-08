"""'Proof of work' material for the final report.

* extra pipeline figures, redrawn with full titles / axis labels from the hash-verified outputs
  (cluster map in PCA space, entity co-occurrence, note lengths, diagnosis -> drug relations);
* a transcript of the executed demo notebook (real code cells and their saved outputs);
* the 16 finale slides, rendered from the team's .pptx;
* the reproducibility, test and validator logs.
"""
import base64
import html
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from charts import AQUA, BLUE, ORANGE, esc, heatmap, hbar, scatter, vbar

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "outputs"
SRC = HERE / "sources"
sys.path.insert(0, str(ROOT / "src"))


# ============================================================================ extra figures
def cluster_map_svg():
    from medbhasha import cluster, pipeline
    from sklearn.decomposition import PCA
    tdf, _ = pipeline.load_test()
    ids = list(tdf["note_id"])
    sp = pd.read_csv(OUT / "ner_predictions_spans.csv")
    rows = list(zip(sp.note_id, sp.entity_type, sp.text))
    Z, _ = cluster.build_features(pipeline.entities_by_note(rows), ids, w_diag=1.0, w_bag=1.0, svd_dim=64, seed=42)
    lab = pd.read_csv(OUT / "clusters.csv").set_index("note_id").loc[ids, "cluster"].to_numpy()
    sil = cluster.internal_scores(Z, lab)["silhouette"]
    assert abs(sil - json.loads((OUT / "cluster_config.json").read_text())["silhouette"]) < 1e-6, sil
    P = PCA(n_components=2, random_state=42).fit_transform(Z)
    summ = pd.read_csv(OUT / "cluster_summary.csv").set_index("cluster")
    name = lambda c: re.sub(r"\s*\(\d+\)$", "", summ.loc[c, "top_diagnoses"].split(";")[0]).strip()
    groups = []
    for c, col in zip((0, 1, 2), (BLUE, ORANGE, AQUA)):
        groups.append((f"C{c} · {name(c)} ({int((lab == c).sum())} notes)", col, [tuple(p) for p in P[lab == c]]))
    bg = [tuple(p) for p in P[lab > 2]]
    lo, hi = P.min(0), P.max(0)
    xt = [round(v, 1) for v in np.arange(np.floor(lo[0] * 5) / 5, hi[0] + 0.2, 0.2)]
    yt = [round(v, 1) for v in np.arange(np.floor(lo[1] * 5) / 5, hi[1] + 0.2, 0.2)]
    return scatter(
        "Phenotype clusters of the 1,691 released notes, projected to 2-D (PCA of the 64-d entity features)",
        bg, groups, "First principal component (PC1)", "Second principal component (PC2)",
        (xt[0], xt[-1]), xt, (yt[0], yt[-1]), yt, height=480,
        subtitle=f"The three largest of 90 clusters are coloured; silhouette recomputed from the saved assignment = {sil:.3f} (matches the report)"), sil


def cooccurrence_svg():
    M = pd.read_csv(OUT / "test_cooccurrence.csv", index_col=0)
    types = list(M.index)
    P = [[M.loc[r, c] / M.loc[r, r] for c in types] for r in types]
    short = [t.replace("NEGATION_UNCERTAINTY", "NEG_UNCERT.") for t in types]
    return heatmap("Entity-type co-occurrence in the NER output on the 1,691 released notes", short, short, P,
                   xlabel="Entity type B (also present in the note)", ylabel="Entity type A (present in the note)",
                   legend_label="P(B present | A present)", height=560,
                   subtitle="Share of notes containing type A that also contain type B (predicted entities)")


def note_length_svg():
    from medbhasha import pipeline
    from medbhasha.tokenizer import tokenize
    notes, _, _ = pipeline.load_train()
    tdf, _ = pipeline.load_test()
    a = np.array([len(t) for t, _ in notes.values()])
    b = np.array([len(tokenize(t)) for t in tdf["note_text"]])
    edges = list(range(0, 201, 20))
    cats = [f"{edges[i]}–{edges[i + 1] - 1}" for i in range(len(edges) - 1)]
    ha = np.histogram(a, bins=edges)[0] / len(a) * 100
    hb = np.histogram(b, bins=edges)[0] / len(b) * 100
    return vbar("Note length: team corpus vs. released notes",
                cats, [(f"Team corpus (232 notes, mean {a.mean():.0f} tokens)", BLUE, list(ha)),
                       (f"Released notes (1,691 notes, mean {b.mean():.0f} tokens)", ORANGE, list(hb))],
                xlabel="Tokens per note", ylabel="Share of notes (%)", ymax=60, yticks=[0, 10, 20, 30, 40, 50, 60],
                fmt="{:.0f}", label_values=True, height=350, value_font=8.5)


def dx_med_svg():
    d = pd.read_csv(OUT / "test_diagnosis_medication_pairs.csv")
    d = d.sort_values(["co_notes", "lift"], ascending=[False, False]).head(12)
    cats = [f"{a} → {b}" for a, b in zip(d.diagnosis, d.medication)]
    return hbar("Most frequent diagnosis → medication pairs in the NER output (released notes)",
                cats, [("Notes", BLUE, list(d.co_notes))], xlabel="Number of notes in which both entities were predicted",
                ylabel="Diagnosis → medication pair", xmax=14, xticks=[0, 2, 4, 6, 8, 10, 12, 14], fmt="{:.0f}", left=400,
                row_h=26, cat_font=12.5,
                subtitle="Computed from within-note co-occurrence of predicted DIAGNOSIS and MEDICATION spans")


# ============================================================================ notebook transcript
_SPAN = re.compile(r"\*\*\[([^\]]+)\]\{([A-Z_]+)\}\*\*")


def _md_entities(md):
    """'**[text]{TYPE}**' -> coloured span; '**x**' -> bold."""
    out, pos = [], 0
    for m in _SPAN.finditer(md):
        out.append(html.escape(md[pos:m.start()]))
        t, ty = m.group(1), m.group(2)
        out.append(f'<span class="ent e-{ty}">{html.escape(t)}<sub>{ty.replace("NEGATION_UNCERTAINTY", "NEG")}</sub></span>')
        pos = m.end()
    out.append(html.escape(md[pos:]))
    s = "".join(out)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"^#+\s*(.*)$", r"<b>\1</b>", s, flags=re.M)
    s = s.replace("```", "")
    return s.replace("\n", "<br>")


def _clip(text, max_lines):
    ls = text.rstrip("\n").split("\n")
    if len(ls) > max_lines:
        ls = ls[:max_lines] + [f"… [{len(ls) - max_lines} more lines in the notebook]"]
    return "\n".join(ls)


def notebook_cells(spec):
    """spec = [(cell_index, caption, opts)]; opts: code_lines, out_lines, md_limit, skip_images."""
    nb = json.loads((SRC / "MedBhasha_Demo_executed.ipynb").read_text(encoding="utf-8"))
    blocks = []
    for idx, caption, opts in spec:
        c = nb["cells"][idx]
        code = "".join(c["source"])
        ec = c.get("execution_count")
        parts = [f'<div class="nbcap">{esc(caption)}</div>',
                 f'<div class="nbin"><span class="prompt">In [{ec if ec else " "}]:</span><pre>{esc(_clip(code, opts.get("code_lines", 10)))}</pre></div>']
        outs, md_n = [], 0
        for o in c.get("outputs", []):
            if o.get("output_type") == "stream":
                t = "".join(o["text"]).strip("\n")
                if t.strip():
                    outs.append(f'<pre class="nbstream">{esc(_clip(t, opts.get("out_lines", 18)))}</pre>')
            elif "data" in o:
                d = o["data"]
                if "image/png" in d and not opts.get("skip_images"):
                    outs.append(f'<img class="nbimg" src="data:image/png;base64,{d["image/png"].strip()}">')
                elif "text/html" in d and not opts.get("skip_html"):
                    h = "".join(d["text/html"])
                    h = re.sub(r"<style scoped>.*?</style>", "", h, flags=re.S)
                    outs.append(f'<div class="nbhtml">{h}</div>')
                elif "text/markdown" in d:
                    md_n += 1
                    if md_n > opts.get("md_limit", 99):
                        continue
                    md = "".join(d["text/markdown"])
                    if opts.get("md_chars") and len(md) > opts["md_chars"]:
                        cut = md.rfind("।", 0, opts["md_chars"])
                        md = md[: (cut + 1) if cut > 0 else opts["md_chars"]] + " …"
                    outs.append(f'<div class="nbmd">{_md_entities(md)}</div>')
        parts.append(f'<div class="nbout"><span class="prompt out">Out:</span><div>{"".join(outs)}</div></div>')
        blocks.append(f'<div class="nbcell">{"".join(parts)}</div>')
    return "".join(blocks)


# ============================================================================ slides
def slide_images(dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    pngs = sorted(dst.glob("slide-*.png"))
    if not pngs:
        pptx = SRC / "JUSL_Health_Home_MedBhasha_Finale.pptx"
        subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(dst), str(pptx)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        pdf = dst / (pptx.stem + ".pdf")
        subprocess.run(["pdftoppm", "-r", "110", "-png", str(pdf), str(dst / "slide")], check=True,
                       stderr=subprocess.DEVNULL)
        pdf.unlink()
        pngs = sorted(dst.glob("slide-*.png"))
    return pngs


def b64img(path: Path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
