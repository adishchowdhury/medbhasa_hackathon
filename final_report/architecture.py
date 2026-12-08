"""Architecture / workflow diagram of the full MedBhasha pipeline as a standalone SVG."""
from charts import FONT, esc

W, H = 1800, 1350
COLW, GAP, X0, BW = 255, 30, 210, 225          # 6 columns
BUS = 1755                                      # right-hand routing bus

STAGES = [  # (label lines, lane top, lane height, accent, tint)
    (["STAGE 0", "Data collection", "& annotation"], 92, 230, "#5b5b5b", "#f4f4f4"),
    (["STAGE 1", "Named-entity", "recognition"], 372, 230, "#257de0", "#eef5fd"),
    (["STAGE 2", "Phenotype", "clustering"], 652, 230, "#00a383", "#eaf8f4"),
    (["STAGE 3", "Retrieval-augmented", "question answering"], 932, 375, "#e0631f", "#fdf1ea"),
]


def cx(col):
    return X0 + col * COLW


def text(x, y, s, size=14, weight="normal", anchor="start", color="#191919", italic=False):
    st = ' font-style="italic"' if italic else ""
    return (f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}" fill="{color}"{st}>{esc(s)}</text>')


def box(col, y, title, lines, accent, h=170, w=BW, x=None, fill="#ffffff", bold_first=False):
    x = cx(col) if x is None else x
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{accent}" stroke-width="1.6"/>',
           f'<rect x="{x}" y="{y}" width="{w}" height="6" rx="3" fill="{accent}"/>',
           text(x + 12, y + 30, title, size=15.5, weight="bold")]
    for i, ln in enumerate(lines):
        if isinstance(ln, tuple):           # (text, style) style in {"bn", "num", "muted"}
            s, style = ln
        else:
            s, style = ln, ""
        color = {"num": accent, "muted": "#5b5b5b"}.get(style, "#2a2a2a")
        weight = "bold" if style == "num" else "normal"
        out.append(text(x + 12, y + 54 + i * 19, s, size=13.2, color=color, weight=weight))
    return "\n".join(out)


def arrow(points, color="#444", label=None, label_at=None, dash=False):
    d = " ".join(f"{'M' if i == 0 else 'L'}{x},{y}" for i, (x, y) in enumerate(points))
    da = ' stroke-dasharray="7 5"' if dash else ""
    out = [f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.2"{da} marker-end="url(#ah)"/>']
    if label:
        lx, ly = label_at
        out.append(f'<rect x="{lx - 4}" y="{ly - 14}" width="{8 + 7.0 * len(label)}" height="19" rx="4" fill="#ffffff" opacity="0.92"/>')
        out.append(text(lx, ly, label, size=12.5, color=color, weight="bold"))
    return "\n".join(out)


def right(col, y):     # midpoint of right edge of a standard box at lane-row y
    return (cx(col) + BW, y + 85)


def left(col, y):
    return (cx(col), y + 85)


def build():
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
         f'aria-label="MedBhasha pipeline architecture">',
         '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
         '<path d="M0,0 L10,5 L0,10 z" fill="#444"/></marker></defs>',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         text(30, 44, "MedBhasha pipeline — Team JUSL Health Home (Jadavpur University)", size=26, weight="bold"),
         text(30, 72, "Offline · deterministic (seed 42) · no pretrained model, no external API · "
                      "from synthetic annotated Bengali notes to grounded, cited answers", size=15, color="#5b5b5b")]
    for (lab, top, hgt, acc, tint) in STAGES:
        s.append(f'<rect x="20" y="{top}" width="{W - 40}" height="{hgt}" rx="14" fill="{tint}" stroke="none"/>')
        s.append(f'<rect x="20" y="{top}" width="8" height="{hgt}" rx="4" fill="{acc}"/>')
        for i, ln in enumerate(lab):
            s.append(text(42, top + 40 + i * 22, ln, size=15 if i else 13, weight="bold",
                          color=acc if i == 0 else "#191919"))

    y0, y1, y2, y3, y3b = 122, 402, 682, 962, 1152
    G, B_, A, O = "#5b5b5b", "#257de0", "#00a383", "#e0631f"

    # ---------------- Stage 0
    s.append(box(0, y0, "1 · Note authoring", ["Synthetic Bengali notes,", "LLM-assisted, team-authored",
                                                 ("40 Round-1 + 192 new notes", "num"), "9 batches · 23 specialties",
                                                 "outpatient · admission ·", "shorthand · informal"], G))
    s.append(box(1, y0, "2 · Inline span markup", ["10-type schema (v1.0)", ("{DX|ডায়াবেটিস}", "num"),
                                                     "15 written conventions", "(C1–C15), organiser worked", "example as tie-breaker"], G))
    s.append(box(2, y0, "3 · Aligner → BIO", ["Deterministic tokenizer", "(shared with inference)", "spans → B-/I-/O tags;",
                                                "rejects token-cutting,", "overlapping or punctuated", "spans"], G))
    s.append(box(3, y0, "4 · Quality gates", ["official validate.py:", ("PASS, 0 errors / 0 warnings", "num"),
                                                "8 Round-1 tags corrected", "dup + near-dup (Jaccard)", "overlap with release ≤ 0.28"], G))
    s.append(box(4, y0, "5 · Gold corpus", [("232 notes", "num"), ("12,060 tokens", "num"), ("2,899 entity spans", "num"),
                                              "all 10 entity types", "CSV: note_id, token, tag"], G))
    s.append(box(5, y0, "6 · EDA", ["type frequencies,", "co-occurrence, lengths", "→ found & fixed the", "organ+symptom split",
                                      "inconsistency (C7)"], G, fill="#fbfbfb"))
    for c in range(4):
        s.append(arrow([right(c, y0), (cx(c + 1) - 2, y0 + 85)]))
    s.append(arrow([(cx(4) + BW // 2 + 40, y0 + 170), (cx(4) + BW // 2 + 40, y0 + 195), (cx(5) + 30, y0 + 195), (cx(5) + 30, y0 + 172)], dash=True))

    # ---------------- Stage 1
    s.append(box(0, y1, "Released notes", [("1,691 Round-2 notes", "num"), "(MB-xxxx), unlabelled;", "used only as input —",
                                             "never for training"], B_, fill="#fbfdff"))
    s.append(box(1, y1, "Tokenizer", ["whitespace + edge", "punctuation split;", "keeps মি.গ্রা., 1/2,", "x-ray, ইসিজি-তে whole"], B_))
    s.append(box(2, y1, "Token features", ["word, 1–4-char affixes,", "shape, ±2 window, bigrams", ("gazetteer: 762 terms", "num"),
                                             "(spelling-normalised)", ("section context: 11 groups", "num"), "(C/O, Dx, Rx, নির্ণয় …)"], B_))
    s.append(box(3, y1, "Linear-chain CRF", ["CRFsuite, L-BFGS", "c1 = c2 = 0.05, 200 iter", "trained only on gold", ("CV F1 0.876 (random)", "num"),
                                               ("CV F1 0.861 (domain-out)", "num")], B_))
    s.append(box(4, y1, "Post-processing", ["punctuation → O", "orphan I-X → B-X", "(always-valid BIO)", "char offsets per span"], B_))
    s.append(box(5, y1, "Predicted entities", [("37,619 spans", "num"), "on 1,691 / 1,691 notes", "BIO CSV (validated),",
                                                 "spans CSV, JSONL"], B_))
    for c in range(5):
        s.append(arrow([right(c, y1), (cx(c + 1) - 2, y1 + 85)]))
    # gold corpus -> CRF training
    gx = cx(4) + BW // 2
    s.append(arrow([(gx, y0 + 170), (gx, y0 + 230), (cx(3) + BW // 2, y0 + 230), (cx(3) + BW // 2, y1 - 2)], color="#444",
                   label="train", label_at=(cx(3) + BW // 2 + 10, y0 + 225)))

    # ---------------- Stage 2
    s.append(box(0, y2, "Entity views", ["A: DIAGNOSIS strings →", "char 2–4-gram TF-IDF", "B: typed bag of DX, SX,", "MED, TEST, PROC, BODY",
                                           "→ word TF-IDF", ("(entities only, no ids)", "muted")], A))
    s.append(box(1, y2, "Fusion + SVD", ["L2-normalise each view", "concatenate 1 : 1", ("truncated SVD → 64-d", "num"), "L2-normalise (cosine)"], A))
    s.append(box(2, y2, "Model search", ["k-means, k = 20…200", "Ward, k = 20…200", "Louvain on cosine", "10-NN graph (4 res.)",
                                           ("42 configurations", "num")], A))
    s.append(box(3, y2, "Internal selection", ["max silhouette (cosine)", "tie-break: min", "Davies–Bouldin", ("no labels of any kind", "muted")], A))
    s.append(box(4, y2, "Phenotype clusters", [("Ward, 90 clusters", "num"), ("silhouette 0.777", "num"), ("Davies–Bouldin 0.717", "num"),
                                                 "sizes 5 – 43 (median 17)"], A))
    s.append(box(5, y2, "Profiles & relations", ["top DX / MED / SX per", "cluster; DX→MED and", "DX→SX lift and PMI", "(co-occurrence)"], A))
    for c in range(5):
        s.append(arrow([right(c, y2), (cx(c + 1) - 2, y2 + 85)]))
    # predicted entities -> clustering
    px = cx(5) + BW // 2
    s.append(arrow([(px, y1 + 170), (px, y1 + 222), (cx(0) + BW // 2, y1 + 222), (cx(0) + BW // 2, y2 - 2)],
                   label="predicted entities", label_at=(cx(1) + 20, y1 + 217)))

    # ---------------- Stage 3
    s.append(box(0, y3, "Bengali query", [("মেটফর্মিন চলছে এবং", "num"), ("HbA1c ৯-এর বেশি এমন", "num"), ("T2DM রোগীদের দেখান", "num"),
                                            "30 released queries", "+ live queries"], O, fill="#fffaf6"))
    s.append(box(1, y3, "Query understanding", ["spelling skeleton + stem", ("73 concepts / 411 variants", "num"), "(synonyms, abbrev., classes)",
                                                  "age / sex / numeric limits", "negation intent"], O))
    s.append(box(2, y3, "Hybrid scoring", ["0.55 · concept coverage", "+ 0.25 · IDF term coverage", "+ 0.20 · BM25 (k1 1.5, b .75)",
                                             "+ 0.10 if disease in Dx", "× 0.3 per violated limit"], O))
    s.append(box(3, y3, "Answer-set selection", ["notes meeting ALL", "conditions first;", "else closest partial", "matches, labelled with", "the missing condition"], O))
    s.append(box(4, y3, "Grounded generation", ["extractive templates:", "counts, aggregated lists,", "per-patient lines, verbatim", "evidence «…»; refuses to",
                                                  "guess if nothing matches"], O))
    s.append(box(5, y3, "Final answer", [("Bengali answer with", "num"), ("[note-id] citations", "num"), "e.g. [n048] ৫০ বছর, পুরুষ",
                                           "— HbA1c ৯.২% …", "md / csv / jsonl"], O, fill="#fffaf6"))
    for c in range(5):
        s.append(arrow([right(c, y3), (cx(c + 1) - 2, y3 + 85)]))
    # knowledge base (row B)
    kbx, kbw = cx(1), COLW + BW
    s.append(box(None, y3b, "Knowledge base (per-note index)", ["232 team notes (gold spans) + 1,691 released notes (predicted spans)",
                                                                  "word keys · concepts with clause polarity (negated / family-history excluded)",
                                                                  "age & sex from header · concepts in the Dx section · BM25 statistics"],
                 O, h=128, w=kbw + 250, x=kbx))
    s.append(arrow([(cx(2) + BW // 2, y3b), (cx(2) + BW // 2, y3 + 172)], label="retrieve", label_at=(cx(2) + BW // 2 + 8, y3b - 6)))
    s.append(text(kbx + 12, y3b + 120, "strict variant: team-only KB (232 notes)", size=12.5, color="#5b5b5b", italic=True))
    # bus: corpus + predictions -> KB
    s.append(f'<path d="M{cx(4) + BW // 2 - 40},{y0} L{cx(4) + BW // 2 - 40},{y0 - 16} L{BUS},{y0 - 16} L{BUS},{y3b + 64}" fill="none" stroke="#444" stroke-width="2.2"/>')
    s.append(f'<path d="M{cx(5) + BW},{y1 + 120} L{BUS},{y1 + 120}" fill="none" stroke="#444" stroke-width="2.2"/>')
    s.append(f'<circle cx="{BUS}" cy="{y1 + 120}" r="4.5" fill="#444"/>')
    s.append(arrow([(BUS, y3b + 64), (kbx + kbw + 252, y3b + 64)]))
    s.append(f'<rect x="{BUS - 170}" y="{y3b + 72}" width="166" height="40" rx="4" fill="#ffffff" opacity="0.92"/>')
    s.append(text(BUS - 8, y3b + 88, "gold corpus +", size=12.5, anchor="end", color="#444", weight="bold"))
    s.append(text(BUS - 8, y3b + 106, "predicted entities", size=12.5, anchor="end", color="#444", weight="bold"))
    s.append(text(30, H - 12, "Solid arrows: data flow. Dashed: analysis feedback. All numbers are from the team's executed, hash-verified run.",
                  size=13, color="#5b5b5b"))
    s.append("</svg>")
    return "\n".join(s)


if __name__ == "__main__":
    import sys
    open(sys.argv[1], "w", encoding="utf-8").write(build())
