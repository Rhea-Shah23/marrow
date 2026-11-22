#!/usr/bin/env python3
"""Turns the CSVs in docs/results/ into the SVG figures in docs/plots/.

Standard library only, on purpose: the plots are part of what has to be
reproducible from a clean checkout, and a plotting dependency is one more thing
that can differ between machines. The charts are plain -- axes, a line or a
bar, direct labels -- because what they show is the point.

    tools/plot.py docs/results docs/plots
"""

import csv
import os
import sys

W, H = 640, 400
ML, MR, MT, MB = 64, 24, 36, 52
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e4e4e4"
PALETTE = ["#2a6fdb", "#d9541e", "#1f9e6e", "#8a4fd6"]


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def nice_max(v):
    for step in (1, 2, 2.5, 5, 10):
        for p in range(-3, 6):
            if step * 10 ** p >= v:
                return step * 10 ** p
    return v


class Chart:
    def __init__(self, title, xlabel, ylabel):
        self.title, self.xlabel, self.ylabel = title, xlabel, ylabel
        self.parts = []

    def frame(self, ymax, xmin, xmax, xticks, yfmt="{:g}"):
        self.ymax, self.xmin, self.xmax = ymax, xmin, xmax
        p = self.parts
        p.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
        p.append(f'<text x="{ML}" y="22" font-size="14" font-weight="600" fill="{INK}">{self.title}</text>')
        for i in range(5):
            y = MT + (H - MT - MB) * i / 4
            v = ymax * (4 - i) / 4
            p.append(f'<line x1="{ML}" x2="{W-MR}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}"/>')
            p.append(f'<text x="{ML-8}" y="{y+4:.1f}" font-size="11" text-anchor="end" fill="{MUTED}">{yfmt.format(v)}</text>')
        for x in xticks:
            px = self.px(x)
            p.append(f'<text x="{px:.1f}" y="{H-MB+16}" font-size="11" text-anchor="middle" fill="{MUTED}">{x:g}</text>')
        p.append(f'<text x="{(ML+W-MR)/2}" y="{H-10}" font-size="12" text-anchor="middle" fill="{MUTED}">{self.xlabel}</text>')
        p.append(f'<text x="16" y="{(MT+H-MB)/2}" font-size="12" text-anchor="middle" fill="{MUTED}" '
                 f'transform="rotate(-90 16 {(MT+H-MB)/2})">{self.ylabel}</text>')

    def px(self, x):
        return ML + (W - ML - MR) * (x - self.xmin) / ((self.xmax - self.xmin) or 1)

    def py(self, y):
        return H - MB - (H - MT - MB) * y / (self.ymax or 1)

    def line(self, pts, color, label, label_at=-1):
        d = " ".join(f"{self.px(x):.1f},{self.py(y):.1f}" for x, y in pts)
        self.parts.append(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="2"/>')
        for x, y in pts:
            self.parts.append(f'<circle cx="{self.px(x):.1f}" cy="{self.py(y):.1f}" r="3" fill="{color}"/>')
        x, y = pts[label_at]
        self.parts.append(f'<text x="{self.px(x)+6:.1f}" y="{self.py(y)-6:.1f}" font-size="12" fill="{color}">{label}</text>')

    def hline(self, y, label, color=MUTED):
        py = self.py(y)
        self.parts.append(f'<line x1="{ML}" x2="{W-MR}" y1="{py:.1f}" y2="{py:.1f}" stroke="{color}" stroke-dasharray="5 4"/>')
        self.parts.append(f'<text x="{W-MR-4}" y="{py-5:.1f}" font-size="11" text-anchor="end" fill="{color}">{label}</text>')

    def save(self, path):
        with open(path, "w") as f:
            f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
                    f'font-family="-apple-system, Helvetica, Arial, sans-serif">\n')
            f.write("\n".join(self.parts))
            f.write("\n</svg>\n")


def thread_sweep(res, out):
    path = os.path.join(res, "thread_sweep.csv")
    if not os.path.exists(path):
        return
    data = rows(path)
    series = {}
    for r in data:
        series.setdefault(r["qos"], []).append((int(r["threads"]), float(r["achieved_gb_per_s"])))
    peak_file = os.path.join(res, "peak.txt")
    peak = float(open(peak_file).read()) if os.path.exists(peak_file) else 0
    ymax = nice_max(max([y for s in series.values() for _, y in s] + [peak]) * 1.05)
    c = Chart("Decode bandwidth by thread count", "threads", "GB/s of weights streamed per second")
    c.frame(ymax, 1, 10, range(1, 11))
    names = {"perf": "performance cores", "eff": "efficiency cores"}
    for i, (k, pts) in enumerate(sorted(series.items())):
        c.line(pts, PALETTE[i], names.get(k, k))
    if peak:
        c.hline(peak, f"measured read bandwidth {peak:.0f} GB/s")
    c.save(os.path.join(out, "thread_sweep.svg"))


def landscape(res, out):
    path = os.path.join(res, "landscape.csv")
    if not os.path.exists(path):
        return
    data = rows(path)
    by_shape = {}
    for r in data:
        by_shape.setdefault((r["type"], r["blocks"]), []).append(r)
    for (ty, blocks), rs in by_shape.items():
        rs.sort(key=lambda r: float(r["gb_per_s"]))
        ymax = nice_max(float(rs[-1]["gb_per_s"]) * 1.05)
        c = Chart(f"Schedule landscape, {ty} x {blocks} blocks ({len(rs)} schedules)",
                  "schedules, slowest to fastest", "GB/s")
        c.frame(ymax, 0, len(rs) - 1, [0, len(rs) // 2, len(rs) - 1])
        for i, r in enumerate(rs):
            color = PALETTE[(int(r["rows"]) - 1) % 4]
            c.parts.append(f'<circle cx="{c.px(i):.1f}" cy="{c.py(float(r["gb_per_s"])):.1f}" r="1.8" fill="{color}" fill-opacity="0.7"/>')
        c.parts.append(f'<text x="{ML+6}" y="{MT+14}" font-size="11" fill="{MUTED}">colour: tile height mod 4</text>')
        c.save(os.path.join(out, f"landscape_{ty}_{blocks}.svg"))


def kernels(res, out):
    path = os.path.join(res, "kernels.csv")
    if not os.path.exists(path):
        return
    data = rows(path)
    groups = {}
    for r in data:
        groups.setdefault((r["shape"], r["threads"]), {})[r["kernel"]] = float(r["gb_per_s"])
    ymax = nice_max(max(v for g in groups.values() for v in g.values()) * 1.1)
    c = Chart("Matvec kernels, streaming from DRAM", "", "GB/s")
    c.frame(ymax, 0, len(groups), [])
    kinds = ["neon-sub", "neon", "jit"]
    colors = dict(zip(kinds, ["#b8b8b8", PALETTE[0], PALETTE[1]]))
    bw = (W - ML - MR) / len(groups) / 4.2
    for gi, ((shape, th), g) in enumerate(sorted(groups.items())):
        x0 = c.px(gi) + bw * 0.6
        for ki, k in enumerate(kinds):
            if k not in g:
                continue
            h = c.py(0) - c.py(g[k])
            x = x0 + ki * bw * 1.05
            c.parts.append(f'<rect x="{x:.1f}" y="{c.py(g[k]):.1f}" width="{bw:.1f}" height="{h:.1f}" fill="{colors[k]}"/>')
            c.parts.append(f'<text x="{x+bw/2:.1f}" y="{c.py(g[k])-4:.1f}" font-size="10" text-anchor="middle" fill="{INK}">{g[k]:.0f}</text>')
        c.parts.append(f'<text x="{x0+bw*1.5:.1f}" y="{H-MB+16}" font-size="11" text-anchor="middle" fill="{MUTED}">{shape}, {th}t</text>')
    for i, k in enumerate(kinds):
        c.parts.append(f'<rect x="{ML+8+i*110}" y="{MT+4}" width="10" height="10" fill="{colors[k]}"/>'
                       f'<text x="{ML+22+i*110}" y="{MT+13}" font-size="11" fill="{MUTED}">{k}</text>')
    c.save(os.path.join(out, "kernels.svg"))


def main():
    res = sys.argv[1] if len(sys.argv) > 1 else "docs/results"
    out = sys.argv[2] if len(sys.argv) > 2 else "docs/plots"
    os.makedirs(out, exist_ok=True)
    thread_sweep(res, out)
    landscape(res, out)
    kernels(res, out)


if __name__ == "__main__":
    main()
