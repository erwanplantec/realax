"""Metric curves as an SVG image (`/api/plot.svg`): live plots to embed in notes,
`![best fitness](/api/plot.svg?path=es/rastrigin&key=best_fitness)`.

Same data as the curves of the page (realax.ui.server.curves): one line per series (mean over its
runs) and, for at most 4 series of several runs, the min..max band. No dependency: the SVG is
written by hand, in the colours of the page.
"""
import math
from html import escape

PAL = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
OTHER = "#6f6e66"
THEMES = {   # background, grid, secondary text, text (as the page's CSS variables)
    "dark": ("#111110", "#2e2e2b", "#9a998f", "#f0efec"),
    "light": ("#ffffff", "#dcdad3", "#6b6a63", "#1d1d1b"),
}


def _nice(span: float, n: int) -> float:
    raw = span / max(n, 1)
    p = 10 ** math.floor(math.log10(raw)) if raw > 0 else 1.0
    f = raw / p
    return (1 if f < 1.5 else 2 if f < 3 else 5 if f < 7 else 10) * p


def _num(v: float) -> str:
    if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e6):
        return f"{v:.2e}"
    return f"{v:.4g}"


def _log(v):
    return math.log10(v) if v is not None and v > 0 else None


def _log_ticks(y0: float, y1: float) -> list[tuple[float, float]]:
    """(position in log10 space, value) of the ticks of a log axis."""
    mult = [1, 2, 5] if y1 - y0 < 1.5 else [1, 3] if y1 - y0 < 4 else [1]
    return [(math.log10(m) + e, m * 10.0 ** e) for e in range(math.floor(y0), math.ceil(y1) + 1) for m in mult
            if y0 - 1e-9 <= math.log10(m) + e <= y1 + 1e-9]


def _color(i: int) -> str:
    return PAL[i] if 0 <= i < len(PAL) else OTHER


def _scale_note(logx: bool, logy: bool) -> str:
    axes = [a for a, on in (("x", logx), ("y", logy)) if on]
    return f" (log {', '.join(axes)})" if axes else ""


def _tick_label(value: float) -> str:
    return _num(value) if 1e-3 <= value < 1e4 else f"{value:.0e}".replace("e-0", "e-").replace("e+0", "e")


def _step_label(s: float) -> str:
    return f"{s / 1000:g}k" if s >= 1000 else f"{s:g}"


def smooth_series(data: dict, alpha: float) -> dict:
    """Exponential moving average of mean / lo / hi (as the page's smoothing)."""
    if not alpha:
        return data

    def ema(arr):
        m, out = None, []
        for v in arr:
            m = None if v is None else v if m is None else alpha * m + (1 - alpha) * v
            out.append(m)
        return out
    return {**data, "series": [{**s, **{k: ema(s[k]) for k in ("mean", "lo", "hi") if k in s}} for s in data["series"]]}


DASHES = ["", "7 4", "2 3", "9 3 2 3", "14 5", "1 5"]   # line styles of the metrics (several on one plot)


def _dash(i: int) -> str:
    d = DASHES[i % len(DASHES)]
    return f' stroke-dasharray="{d}"' if d else ""


def plot_svg(data: dict, title: str = "", width: int = 640, height: int = 320, theme: str = "dark",
             log: bool = False, logx: bool = False, xmin: float | None = None, xmax: float | None = None,
             ymin: float | None = None, ymax: float | None = None) -> str:
    """SVG of curves(...) output ({key, grid, series: [{name, n_runs, mean, lo, hi}]}).

    A series may have its own `grid` (steps), `ci` (colour index, default: its position) and `dash`
    (line style index). `data["legend"]`: [{label, ci, dash}] instead of one entry per series.
    log / logx: log10 axes (values / steps <= 0 are not drawn). xmin..ymax: axis limits (None: from
    the data). theme: dark | light."""
    BG, GRID, INK, TEXT = THEMES.get(theme, THEMES["dark"])
    width, height = max(200, min(int(width), 2400)), max(120, min(int(height), 1600))
    key = data.get("key", "")
    raw = [(i, s) for i, s in enumerate(data.get("series", [])) if s.get("n_runs")]
    series = []   # (index, series, [(step, mean, lo, hi)]) in the step range, in plot space
    for i, s in raw:
        pts = []
        for k, step in enumerate(s.get("grid") or data.get("grid") or []):
            if (logx and step <= 0) or (xmin is not None and step < xmin) or (xmax is not None and step > xmax):
                continue
            m, lo, hi = s["mean"][k], (s.get("lo") or [None] * (k + 1))[k], (s.get("hi") or [None] * (k + 1))[k]
            if log:
                m, lo, hi = _log(m), _log(lo), _log(hi)
            pts.append((step, m, lo, hi))
        series.append((i, s, pts))
    legend = data.get("legend")
    if legend is None:
        legend = [{"label": s["name"] + (f" (n={s['n_runs']})" if s["n_runs"] > 1 else ""), "ci": s.get("ci", i),
                   "dash": s.get("dash", 0)} for i, s in raw] if len(raw) > 1 else []
    pad = {"l": 58, "r": 14, "t": 30 if title else 12, "b": 28 + (18 * math.ceil(len(legend) / 3) if legend else 0)}
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
           f'font-family="ui-monospace, Menlo, monospace" font-size="11">',
           f'<rect width="100%" height="100%" rx="8" fill="{BG}"/>']
    if title:
        out.append(f'<text x="{pad["l"]}" y="19" fill="{TEXT}" font-size="12.5" font-family="-apple-system, sans-serif" '
                   f'font-weight="600">{escape(title)}</text>')

    def message(text):
        out.append(f'<text x="{width / 2}" y="{height / 2}" fill="{INK}" text-anchor="middle">{escape(text)}</text></svg>')
        return "".join(out)
    if not raw or not any(s.get("grid") or data.get("grid") for _, s in raw):
        return message(f"nothing logged yet{' for ' + key if key else ''}")
    steps = [p[0] for _, _, pts in series for p in pts]
    if not steps:
        return message("nothing logged in this step range" if xmin is not None or xmax is not None else "no positive step on a log scale")
    bands = len(series) <= 4
    vals = [v for _, s, pts in series for p in pts
            for v in ((p[2], p[3]) if bands and s["n_runs"] > 1 else (p[1],)) if v is not None]
    if not vals:
        return message(f"no positive value of {key} to draw on a log scale" if log else f"nothing logged for {key}")
    # y axis: from the data (with a margin), or the limits given
    y0, y1 = min(vals), max(vals)
    if not y1 > y0:
        m = abs(y0) * 0.1 or 1.0
        y0, y1 = y0 - m, y1 + m
    m = (y1 - y0) * 0.04
    y0, y1 = y0 - m, y1 + m
    lim = lambda v: None if v is None else (_log(v) if log else float(v))
    a, b = lim(ymin), lim(ymax)
    if a is not None and (b if b is not None else y1) > a:
        y0 = a
    if b is not None and b > y0:
        y1 = b
    # x axis: 0 (first logged step on a log scale) .. last step, or the limits given
    W, H = width - pad["l"] - pad["r"], height - pad["t"] - pad["b"]
    lo_x = xmin if xmin is not None and (not logx or xmin > 0) else (min(steps) if logx else 0.0)
    hi_x = xmax if xmax is not None and xmax > lo_x else max(max(steps), lo_x + 1)
    fx = math.log10 if logx else (lambda v: v)
    xa, xb = fx(lo_x), fx(hi_x)
    if not xb > xa:
        xa, xb = xa - 0.5, xb + 0.5
    X = lambda v: pad["l"] + (fx(v) - xa) / (xb - xa) * W
    Y = lambda v: pad["t"] + (y1 - v) / (y1 - y0) * H
    if log:
        ticks = _log_ticks(y0, y1)
    else:
        ys = _nice(y1 - y0, 5)
        ticks = [(k * ys, k * ys) for k in range(math.ceil(y0 / ys - 1e-9), math.floor(y1 / ys + 1e-9) + 1)]
    for pos, value in ticks:
        y = Y(pos)
        label = _tick_label(value) if log else _num(value)
        out.append(f'<line x1="{pad["l"]}" x2="{width - pad["r"]}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}"/>'
                   f'<text x="{pad["l"] - 6}" y="{y + 4:.1f}" fill="{INK}" text-anchor="end">{label}</text>')
    if logx:
        xticks, last = [], -math.inf
        for _, v in _log_ticks(xa, xb):
            if X(v) - last >= 40:   # no overlapping labels
                xticks.append(v)
                last = X(v)
    else:
        xs = max(1.0, _nice(hi_x - lo_x, max(2, int(W / 90))))
        xticks = [k * xs for k in range(math.ceil(lo_x / xs - 1e-9), math.floor(hi_x / xs + 1e-9) + 1)]
    for v in xticks:
        out.append(f'<text x="{X(v):.1f}" y="{pad["t"] + H + 16}" fill="{INK}" text-anchor="middle">{_step_label(v)}</text>')
    out.append(f'<clipPath id="plotarea"><rect x="{pad["l"]}" y="{pad["t"]}" width="{W}" height="{H}"/></clipPath>'
               f'<g clip-path="url(#plotarea)">')
    for i, ser, pts in series:
        color, dash = _color(ser.get("ci", i)), _dash(ser.get("dash", 0))
        if bands and ser["n_runs"] > 1:
            band = [(g, lo, hi) for g, _, lo, hi in pts if lo is not None and hi is not None]
            if band:
                poly = " ".join(f"{X(g):.1f},{Y(hi):.1f}" for g, _, hi in band) + " " + \
                       " ".join(f"{X(g):.1f},{Y(lo):.1f}" for g, lo, _ in reversed(band))
                out.append(f'<polygon points="{poly}" fill="{color}" fill-opacity="0.14"/>')
        segs, cur = [], []
        for g, v, _, _ in pts:
            if v is None:
                if cur:
                    segs.append(cur)
                cur = []
            else:
                cur.append(f"{X(g):.1f},{Y(v):.1f}")
        if cur:
            segs.append(cur)
        for seg in segs:
            if len(seg) == 1:
                cx, cy = seg[0].split(",")
                out.append(f'<circle cx="{cx}" cy="{cy}" r="3" fill="{color}"/>')
            else:
                out.append(f'<polyline points="{" ".join(seg)}" fill="none" stroke="{color}" stroke-width="1.7"'
                           f'{dash} stroke-linejoin="round"/>')
    out.append("</g>")
    col_w = (width - pad["l"] - pad["r"]) / 3
    for j, e in enumerate(legend):
        lx, ly = pad["l"] + (j % 3) * col_w, pad["t"] + H + 34 + 18 * (j // 3)
        label = e["label"] if len(e["label"]) <= 38 else e["label"][:37] + "…"
        color = _color(e["ci"]) if e.get("ci") is not None and e["ci"] >= 0 else INK
        out.append(f'<line x1="{lx:.1f}" x2="{lx + 18:.1f}" y1="{ly - 4}" y2="{ly - 4}" stroke="{color}" stroke-width="2"'
                   f'{_dash(e.get("dash", 0))}/><text x="{lx + 24:.1f}" y="{ly}" fill="{TEXT}">{escape(label)}</text>')
    out.append(f'<text x="{width - pad["r"]}" y="{pad["t"] - 4 if title else 11}" fill="{INK}" text-anchor="end">'
               f'{escape(key)}{_scale_note(logx, log)}</text></svg>')
    return "".join(out)
