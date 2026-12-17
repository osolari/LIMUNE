"""Generate the LIMUNE logo: a chambered nautilus cut in half.

The shell is a logarithmic spiral r = exp(b theta) whose radius doubles every 225 degrees (about
threefold per turn, as in Nautilus): equal angle per doubling, the log-uniform prior over
neighbourhood sizes drawn literally. Colours: steelblue shell, goldenrod living chamber, black outline.

    python docs/assets/make_logo.py      # writes limune-logo.svg and limune-wordmark.svg here
"""
from __future__ import annotations

import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
B = math.log(2.0) / (1.25 * math.pi)       # radius doubles every 225 degrees (about 3-fold per turn, as in Nautilus)
TURNS = 3.0
CHAMBERS_PER_TURN = 12
BODY = 0.27                                 # living chamber, in turns
ROT = -0.30 * math.pi                       # orientation of the drawing


def r(theta: float) -> float:
    return math.exp(B * theta)


def raw(theta: float, scale: float = 1.0) -> tuple[float, float]:
    rr = scale * r(theta)
    return rr * math.cos(theta + ROT), -rr * math.sin(theta + ROT)


def mark(size: float = 512.0, margin: float = 0.07) -> str:
    t_end = TURNS * 2 * math.pi
    t_sept_end = t_end - BODY * 2 * math.pi
    ts = [t_end * i / 1500 for i in range(1501)]
    xs, ys = zip(*(raw(t) for t in ts))
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    k = size * (1 - 2 * margin) / max(x1 - x0, y1 - y0)
    ox = size / 2 - k * (x0 + x1) / 2
    oy = size / 2 - k * (y0 + y1) / 2

    def P(theta, scale=1.0):
        x, y = raw(theta, scale)
        return ox + k * x, oy + k * y

    def path(t0, t1, n=40, scale=1.0):
        return " ".join("%.2f,%.2f" % P(t0 + (t1 - t0) * i / n, scale) for i in range(n + 1))

    out = []
    step = 2 * math.pi / CHAMBERS_PER_TURN
    chambers, t = [], 2 * math.pi
    while t + step <= t_sept_end + 1e-9:
        chambers.append((t, t + step))
        t += step
    n_ch = len(chambers)
    for i, (u0, u1) in enumerate(chambers):
        poly = path(u0, u1) + " " + path(u1 - 2 * math.pi, u0 - 2 * math.pi)
        a = 0.30 + 0.70 * i / max(n_ch - 1, 1)                 # steelblue blended with white, solid
        col = "#%02x%02x%02x" % tuple(round(255 * (1 - a) + c * a) for c in (70, 130, 180))
        out.append(f'<polygon points="{poly}" fill="{col}" stroke="{col}" stroke-width="0.9"/>')
    u0 = chambers[-1][1]
    poly = path(u0, t_end, 80) + " " + path(t_end - 2 * math.pi, u0 - 2 * math.pi, 80)
    out.append(f'<polygon points="{poly}" fill="#DAA520" stroke="#DAA520" stroke-width="0.9"/>')
    for u, _ in chambers[1:] + [(chambers[-1][1], None)]:
        xa, ya = P(u - 2 * math.pi)
        xb, yb = P(u)
        mx, my = (xa + xb) / 2, (ya + yb) / 2
        qx, qy = mx - 0.22 * (yb - ya), my + 0.22 * (xb - xa)
        w = max(1.0, 0.035 * k * r(u - 2 * math.pi))
        out.append(f'<path d="M {xa:.2f},{ya:.2f} Q {qx:.2f},{qy:.2f} {xb:.2f},{yb:.2f}" fill="none" stroke="#000" '
                   f'stroke-width="{min(w, 4.5):.2f}" stroke-linecap="round"/>')
    sip = (1 + math.exp(-2 * math.pi * B)) / 2
    out.append(f'<polyline points="{path(2 * math.pi + step, t_sept_end, 300, sip)}" fill="none" stroke="#000" '
               f'stroke-opacity="0.3" stroke-width="2.2"/>')
    out.append(f'<polyline points="{path(0.0, t_end, 900)}" fill="none" stroke="#000" stroke-width="{0.022 * size:.2f}" '
               f'stroke-linejoin="round" stroke-linecap="round"/>')
    xa, ya = P(t_end - 2 * math.pi)
    xb, yb = P(t_end)
    out.append(f'<line x1="{xa:.2f}" y1="{ya:.2f}" x2="{xb:.2f}" y2="{yb:.2f}" stroke="#000" '
               f'stroke-width="{0.022 * size:.2f}" stroke-linecap="round"/>')
    return "\n  ".join(out)


def main() -> None:
    body = mark(512)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">\n'
           f'  <title>LIMUNE</title>\n  {body}\n</svg>\n')
    open(os.path.join(HERE, "limune-logo.svg"), "w").write(svg)
    word = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1560 512" width="1560" height="512">\n'
            f'  <title>LIMUNE</title>\n  {body}\n'
            f'  <text x="560" y="300" font-family="Helvetica Neue, Helvetica, Arial, sans-serif" font-size="210" '
            f'font-weight="600" letter-spacing="14" fill="#000">LIMUNE</text>\n'
            f'  <text x="566" y="380" font-family="Helvetica Neue, Helvetica, Arial, sans-serif" font-size="35" '
            f'fill="#4682B4">Likelihood-Integrated MUlti-scale Neighbour Embedding</text>\n</svg>\n')
    open(os.path.join(HERE, "limune-wordmark.svg"), "w").write(word)
    print("wrote limune-logo.svg and limune-wordmark.svg")


if __name__ == "__main__":
    main()
