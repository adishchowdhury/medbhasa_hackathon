"""Small static-SVG chart helpers for the final report.

Charts are written as SVG text and rendered by Chromium, so Bengali labels are shaped
correctly by HarfBuzz (Matplotlib's default text engine does not shape Bengali conjuncts).
Every chart carries a title and labelled axes.
"""
import html
import math

FONT = "'Noto Sans','Noto Sans Bengali',sans-serif"
INK, MUTED, GRID, AXIS = "#191919", "#5b5b5b", "#e4e4e4", "#9a9a9a"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def esc(s):
    return html.escape(str(s), quote=True)


def _text(x, y, s, size=12, anchor="start", weight="normal", color=INK, rotate=None, extra=""):
    tr = f' transform="rotate({rotate} {x:.1f} {y:.1f})"' if rotate is not None else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" '
            f'font-weight="{weight}" fill="{color}" font-family="{FONT}"{tr}{extra}>{esc(s)}</text>')


def _bar_path(x, y0, w, y1, r=3, horizontal=False):
    """Bar anchored at the baseline with a rounded data end (vertical: top, horizontal: right)."""
    if not horizontal:
        top, bot = min(y0, y1), max(y0, y1)
        h = bot - top
        r = min(r, w / 2, h)
        return (f'M{x:.1f},{bot:.1f} L{x:.1f},{top + r:.1f} Q{x:.1f},{top:.1f} {x + r:.1f},{top:.1f} '
                f'L{x + w - r:.1f},{top:.1f} Q{x + w:.1f},{top:.1f} {x + w:.1f},{top + r:.1f} L{x + w:.1f},{bot:.1f} Z')
    # horizontal: x is the y-position (top), y0 = baseline x, y1 = end x, w = bar thickness
    yt, x0, x1 = x, y0, y1
    r = min(r, w / 2, max(0.0, x1 - x0))
    return (f'M{x0:.1f},{yt:.1f} L{x1 - r:.1f},{yt:.1f} Q{x1:.1f},{yt:.1f} {x1:.1f},{yt + r:.1f} '
            f'L{x1:.1f},{yt + w - r:.1f} Q{x1:.1f},{yt + w:.1f} {x1 - r:.1f},{yt + w:.1f} L{x0:.1f},{yt + w:.1f} Z')


def _legend(series, x_right, y, size=12):
    """Legend row, right-aligned; series = [(name, color), ...]."""
    out, x = [], x_right
    items = []
    for name, color in reversed(series):
        wtxt = 7.2 * len(name) * size / 12 + 4
        x -= wtxt
        items.append(_text(x, y + 4, name, size=size, color=INK))
        x -= 16
        items.append(f'<rect x="{x:.1f}" y="{y - 6:.1f}" width="11" height="11" rx="2" fill="{color}"/>')
        x -= 18
    out.extend(items)
    return "".join(out)


def _frame(width, height, title, subtitle=None):
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
         f'role="img" aria-label="{esc(title)}">', f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
         _text(14, 24, title, size=15, weight="bold")]
    if subtitle:
        s.append(_text(14, 43, subtitle, size=11.5, color=MUTED))
    return s


def vbar(title, categories, series, xlabel, ylabel, ymax, yticks, width=760, height=370, subtitle=None,
         fmt="{:.2f}", ymin=0.0, log=False, label_values=True, rotate_xticks=0, legend=True, cat_font=11.5,
         value_font=9.5):
    """Grouped vertical bar chart. series = [(name, color, [values per category]), ...]."""
    L, R, T, B = 66, 16, 70 if subtitle else 56, 64 + (28 if rotate_xticks else 0)
    pw, ph = width - L - R, height - T - B
    s = _frame(width, height, title, subtitle)
    if log:
        lo, hi = math.log10(max(ymin, 1e-9)), math.log10(ymax)
        ys = lambda v: T + ph - (math.log10(max(v, ymin)) - lo) / (hi - lo) * ph
    else:
        ys = lambda v: T + ph - (v - ymin) / (ymax - ymin) * ph
    for t in yticks:
        y = ys(t)
        s.append(f'<line x1="{L}" x2="{L + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(_text(L - 6, y + 4, (f"{t:g}" if not isinstance(t, str) else t), size=10.5, anchor="end", color=MUTED))
    s.append(f'<line x1="{L}" x2="{L + pw}" y1="{T + ph}" y2="{T + ph}" stroke="{AXIS}" stroke-width="1"/>')
    n, m = len(categories), len(series)
    gw = pw / n
    inner = gw * (0.78 if m > 1 else 0.62)
    bw = inner / m
    for i, c in enumerate(categories):
        gx = L + i * gw + (gw - inner) / 2
        for j, (name, color, vals) in enumerate(series):
            v = vals[i]
            if v is None:
                continue
            x = gx + j * bw + 1
            y = ys(v)
            s.append(f'<path d="{_bar_path(x, T + ph, bw - 2, y)}" fill="{color}"><title>{esc(c)} · {esc(name)}: {fmt.format(v)}</title></path>')
            if label_values:
                s.append(_text(x + (bw - 2) / 2, y - 4, fmt.format(v), size=value_font, anchor="middle", color=INK))
        cx = L + i * gw + gw / 2
        if rotate_xticks:
            s.append(_text(cx + 4, T + ph + 14, c, size=cat_font, anchor="end", color=INK, rotate=-rotate_xticks))
        else:
            for k, part in enumerate(str(c).split("\n")):
                s.append(_text(cx, T + ph + 17 + k * 14, part, size=cat_font, anchor="middle", color=INK))
    s.append(_text(L + pw / 2, height - 10, xlabel, size=12, anchor="middle", weight="bold", color=INK))
    s.append(_text(16, T + ph / 2, ylabel, size=12, anchor="middle", weight="bold", color=INK, rotate=-90))
    if legend and m > 1:
        s.append(_legend([(nm, col) for nm, col, _ in series], width - R, T - 16))
    s.append("</svg>")
    return "\n".join(s)


def hbar(title, categories, series, xlabel, ylabel, xmax, xticks, width=760, height=None, subtitle=None,
         fmt="{:.1f}", left=230, row_h=None, cat_font=12, legend=True, label_values=True):
    """Grouped horizontal bar chart (categories top -> bottom)."""
    n, m = len(categories), len(series)
    row_h = row_h or (14 + 12 * m)
    T = 70 if subtitle else 58
    B = 50
    height = height or (T + B + n * row_h)
    L, R = left, 52
    pw, ph = width - L - R, n * row_h
    s = _frame(width, height, title, subtitle)
    xs = lambda v: L + v / xmax * pw
    for t in xticks:
        x = xs(t)
        s.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{T}" y2="{T + ph}" stroke="{GRID}" stroke-width="1"/>')
        s.append(_text(x, T + ph + 15, f"{t:g}", size=10.5, anchor="middle", color=MUTED))
    s.append(f'<line x1="{L}" x2="{L}" y1="{T}" y2="{T + ph}" stroke="{AXIS}" stroke-width="1"/>')
    inner = row_h * 0.78
    bh = inner / m
    for i, c in enumerate(categories):
        gy = T + i * row_h + (row_h - inner) / 2
        for j, (name, color, vals) in enumerate(series):
            v = vals[i]
            y = gy + j * bh + 1
            s.append(f'<path d="{_bar_path(y, L, bh - 2, xs(v), horizontal=True)}" fill="{color}"><title>{esc(c)} · {esc(name)}: {fmt.format(v)}</title></path>')
            if label_values:
                s.append(_text(xs(v) + 4, y + (bh - 2) / 2 + 3.5, fmt.format(v), size=9.5, color=INK))
        s.append(_text(L - 8, T + i * row_h + row_h / 2 + 4, c, size=cat_font, anchor="end", color=INK))
    s.append(_text(L + pw / 2, height - 10, xlabel, size=12, anchor="middle", weight="bold"))
    s.append(_text(16, T + ph / 2, ylabel, size=12, anchor="middle", weight="bold", rotate=-90))
    if legend and m > 1:
        s.append(_legend([(nm, col) for nm, col, _ in series], width - R, T - 16))
    s.append("</svg>")
    return "\n".join(s)


def lines(title, series, xlabel, ylabel, xlim, xticks, ylim, yticks, width=760, height=370, subtitle=None,
          points=None, xfmt="{:g}", yfmt="{:g}", label_last=True, highlight=None):
    """Line chart. series = [(name, color, [(x, y), ...])]; points = [(name, color, [(x, y, label), ...])]."""
    L, R, T, B = 66, 20, 70 if subtitle else 56, 56
    pw, ph = width - L - R, height - T - B
    s = _frame(width, height, title, subtitle)
    xs = lambda v: L + (v - xlim[0]) / (xlim[1] - xlim[0]) * pw
    ys = lambda v: T + ph - (v - ylim[0]) / (ylim[1] - ylim[0]) * ph
    for t in yticks:
        s.append(f'<line x1="{L}" x2="{L + pw}" y1="{ys(t):.1f}" y2="{ys(t):.1f}" stroke="{GRID}"/>')
        s.append(_text(L - 6, ys(t) + 4, yfmt.format(t), size=10.5, anchor="end", color=MUTED))
    for t in xticks:
        s.append(f'<line x1="{xs(t):.1f}" x2="{xs(t):.1f}" y1="{T + ph}" y2="{T + ph + 4}" stroke="{AXIS}"/>')
        s.append(_text(xs(t), T + ph + 17, xfmt.format(t), size=10.5, anchor="middle", color=MUTED))
    s.append(f'<line x1="{L}" x2="{L + pw}" y1="{T + ph}" y2="{T + ph}" stroke="{AXIS}"/>')
    s.append(f'<line x1="{L}" x2="{L}" y1="{T}" y2="{T + ph}" stroke="{AXIS}"/>')
    if highlight:
        hx, hlabel = highlight
        s.append(f'<line x1="{xs(hx):.1f}" x2="{xs(hx):.1f}" y1="{T}" y2="{T + ph}" stroke="{MUTED}" stroke-dasharray="4 3"/>')
        s.append(_text(xs(hx) + 5, T + 12, hlabel, size=10.5, color=MUTED))
    for name, color, pts in series:
        d = " ".join(f"{'M' if k == 0 else 'L'}{xs(x):.1f},{ys(y):.1f}" for k, (x, y) in enumerate(pts))
        s.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2"/>')
        for x, y in pts:
            s.append(f'<circle cx="{xs(x):.1f}" cy="{ys(y):.1f}" r="3.6" fill="{color}" stroke="#fff" stroke-width="1.5">'
                     f'<title>{esc(name)}: x={x:g}, y={y:.3f}</title></circle>')
    if points:
        for name, color, pts in points:
            for x, y, lab in pts:
                s.append(f'<rect x="{xs(x) - 4.5:.1f}" y="{ys(y) - 4.5:.1f}" width="9" height="9" fill="{color}" stroke="#fff" '
                         f'stroke-width="1.5" transform="rotate(45 {xs(x):.1f} {ys(y):.1f})"><title>{esc(name)} {esc(lab)}</title></rect>')
    legend_items = [(n, c) for n, c, _ in series] + [(n, c) for n, c, _ in (points or [])]
    if len(legend_items) > 1:
        s.append(_legend(legend_items, width - R, T - 16))
    s.append(_text(L + pw / 2, height - 10, xlabel, size=12, anchor="middle", weight="bold"))
    s.append(_text(16, T + ph / 2, ylabel, size=12, anchor="middle", weight="bold", rotate=-90))
    s.append("</svg>")
    return "\n".join(s)


def _blue_ramp(t):
    """Sequential single-hue ramp (light -> dark blue), t in [0, 1]."""
    a, b = (0xf1, 0xf6, 0xfd), (0x0d, 0x4a, 0x96)
    c = [round(a[i] + (b[i] - a[i]) * t) for i in range(3)]
    return "#%02x%02x%02x" % tuple(c), (t > 0.55)


def heatmap(title, rows, cols, M, xlabel, ylabel, legend_label, width=760, height=560, subtitle=None, fmt="{:.2f}"):
    """M[i][j] in [0, 1]; sequential blue; every cell carries its value as text."""
    L, T, R, B = 190, 70 if subtitle else 58, 110, 130
    n, m = len(rows), len(cols)
    cw, ch = (width - L - R) / m, (height - T - B) / n
    s = _frame(width, height, title, subtitle)
    for i in range(n):
        s.append(_text(L - 8, T + i * ch + ch / 2 + 4, rows[i], size=10.5, anchor="end"))
        for j in range(m):
            v = M[i][j]
            col, dark = _blue_ramp(v)
            x, y = L + j * cw, T + i * ch
            s.append(f'<rect x="{x + 1:.1f}" y="{y + 1:.1f}" width="{cw - 2:.1f}" height="{ch - 2:.1f}" rx="2" fill="{col}">'
                     f'<title>{esc(rows[i])} → {esc(cols[j])}: {fmt.format(v)}</title></rect>')
            s.append(_text(x + cw / 2, y + ch / 2 + 3.5, fmt.format(v), size=9, anchor="middle", color="#ffffff" if dark else INK))
    for j in range(m):
        x = L + j * cw + cw / 2
        s.append(_text(x + 3, T + n * ch + 10, cols[j], size=10.5, anchor="end", rotate=-40))
    s.append(_text(L + (width - L - R) / 2, height - 10, xlabel, size=12, anchor="middle", weight="bold"))
    s.append(_text(16, T + n * ch / 2, ylabel, size=12, anchor="middle", weight="bold", rotate=-90))
    lx, lh = width - R + 30, n * ch
    for k in range(50):
        col, _ = _blue_ramp(1 - k / 49)
        s.append(f'<rect x="{lx}" y="{T + k * lh / 50:.1f}" width="14" height="{lh / 50 + 0.6:.1f}" fill="{col}"/>')
    for t in (0, 0.5, 1):
        s.append(_text(lx + 20, T + (1 - t) * lh + 4, f"{t:g}", size=10, color=MUTED))
    s.append(_text(lx + 62, T + lh / 2, legend_label, size=10.5, anchor="middle", color=INK, rotate=-90))
    s.append("</svg>")
    return "\n".join(s)


def scatter(title, background, groups, xlabel, ylabel, xlim, xticks, ylim, yticks, width=760, height=470, subtitle=None):
    """background = [(x, y)] in grey; groups = [(name, color, [(x, y)])] drawn on top."""
    L, R, T, B = 66, 20, 70 if subtitle else 56, 56
    pw, ph = width - L - R, height - T - B
    s = _frame(width, height, title, subtitle)
    xs = lambda v: L + (v - xlim[0]) / (xlim[1] - xlim[0]) * pw
    ys = lambda v: T + ph - (v - ylim[0]) / (ylim[1] - ylim[0]) * ph
    for t in yticks:
        s.append(f'<line x1="{L}" x2="{L + pw}" y1="{ys(t):.1f}" y2="{ys(t):.1f}" stroke="{GRID}"/>')
        s.append(_text(L - 6, ys(t) + 4, f"{t:g}", size=10.5, anchor="end", color=MUTED))
    for t in xticks:
        s.append(f'<line x1="{xs(t):.1f}" x2="{xs(t):.1f}" y1="{T}" y2="{T + ph}" stroke="{GRID}"/>')
        s.append(_text(xs(t), T + ph + 17, f"{t:g}", size=10.5, anchor="middle", color=MUTED))
    s.append(f'<line x1="{L}" x2="{L + pw}" y1="{T + ph}" y2="{T + ph}" stroke="{AXIS}"/>')
    s.append(f'<line x1="{L}" x2="{L}" y1="{T}" y2="{T + ph}" stroke="{AXIS}"/>')
    for x, y in background:
        s.append(f'<circle cx="{xs(x):.1f}" cy="{ys(y):.1f}" r="2.3" fill="#b9b9b9" opacity="0.7"/>')
    for name, color, pts in groups:
        for x, y in pts:
            s.append(f'<circle cx="{xs(x):.1f}" cy="{ys(y):.1f}" r="4" fill="{color}" stroke="#fff" stroke-width="1"><title>{esc(name)}</title></circle>')
    # legend (stacked, top-left inside plot)
    ly = T + 14
    items = [(n, c) for n, c, _ in groups] + [("all other clusters", "#b9b9b9")]
    box_w = max(7.0 * len(n) for n, _ in items) + 34
    s.append(f'<rect x="{L + 8}" y="{T + 2}" width="{box_w:.0f}" height="{len(items) * 19 + 8}" rx="5" fill="#ffffff" opacity="0.9" stroke="{GRID}"/>')
    for k, (n, c) in enumerate(items):
        s.append(f'<circle cx="{L + 22}" cy="{ly + k * 19:.1f}" r="5" fill="{c}"/>')
        s.append(_text(L + 34, ly + k * 19 + 4, n, size=11.5))
    s.append(_text(L + pw / 2, height - 10, xlabel, size=12, anchor="middle", weight="bold"))
    s.append(_text(16, T + ph / 2, ylabel, size=12, anchor="middle", weight="bold", rotate=-90))
    s.append("</svg>")
    return "\n".join(s)
