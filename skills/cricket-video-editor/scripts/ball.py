"""Path of the ball after the hit. It gives two proposals, always to be checked on the sheet:
batting: when the ball meets the net or boundary (sharp bend or stop); catch: when and where the ball ends in someone's hands."""
import numpy as np
from lib import *


def blobs(P, r, a, b):
    """Small, lonely, ball-coloured spots on every native frame: list of (time, n x 4: x, y levelled, area, loneliness)."""
    W, H = P.size(r)
    y1, sky = int(P.view(r, a)["far"][1]) // 2 * 2, int(P.view(r, a)["far"][0] / 2)
    T, G = zip(*[(t, im.copy()) for t, im in frames(P, r, a, b, crop=(0, 0, W, y1), scale=.5)])
    lo, hi = [np.array(v) for v in P.c.get("ball_hsv", [[22, 45, 110], [50, 255, 255]])]
    bg = np.median(np.stack(G[::max(1, len(G) // 15)]), 0).astype(np.uint8)
    out = []
    for k, t in enumerate(T):
        im = G[k]
        d = cv2.absdiff(im, bg).max(2)
        for j in (k - 4, k + 4):                       # among people: moving now, not just different from the background
            if 0 <= j < len(G):
                d[sky:] = np.minimum(d[sky:], cv2.absdiff(im[sky:], G[j][sky:]).max(2))
        c = cv2.inRange(cv2.cvtColor(im, cv2.COLOR_BGR2HSV), lo, hi)
        m = ((d > 24) & (c > 0)).astype(np.uint8)
        m[:sky] |= (d[:sky] > 16).astype(np.uint8)     # against the dark sky a far ball is small and pale: no colour test
        n, _, st, ce = cv2.connectedComponentsWithStats(m, connectivity=8)
        q = []
        for i in range(1, n):
            x0, y0, w, h, area = st[i]
            if not 3 <= area <= 400 or max(w, h) >= 34:
                continue
            alone = 1.
            if y0 >= sky:                                # a ball stands alone; a yellow patch of a shirt has more of its colour around it
                z = c[max(0, y0 - 6):y0 + h + 6, max(0, x0 - 6):x0 + w + 6]
                alone = 1 - (np.count_nonzero(z) - area) / max(1, z.size - area)
                if alone < .85:
                    continue
            q.append((ce[i][0] * 2, ce[i][1] * 2, area, alone))
        q.sort(key=lambda v: -v[2] * v[3] ** 4)
        q = np.array([v for v in q if v[1] < 2 * sky][:15] + [v for v in q if v[1] >= 2 * sky][:15], float).reshape(-1, 4)
        if len(q):
            q[:, 0], q[:, 1] = to_level(P, r, t, q[:, 0], q[:, 1])
        out.append((t, q))
    return out


def path(B, vmax=170, gap=2, first=.35):
    """Longest smooth flight through the spots that starts within the first moments (dynamic programming over pairs)."""
    best, back = {}, {}
    for k in range(len(B)):
        for i, p in enumerate(B[k][1]):
            for g in range(1, gap + 2):
                if k - g < 0:
                    break
                for j, q in enumerate(B[k - g][1]):
                    v = (p[:2] - q[:2]) / g
                    n = np.hypot(*v)
                    if n > vmax:
                        continue
                    s, prev = (1. if n > 6 and B[k - g][0] - B[0][0] < first else -99.), None
                    for (kk, jj, gg), (s0, v0) in best.get((k - g, j), {}).items():
                        if n < 3 and s0 < 5:              # only a ball that is already known may be slow
                            continue
                        bend = (np.hypot(*(v - v0)) / (3 + .2 * n)) ** 2 / 4
                        if bend > 3:                      # a flight bends slowly; it never jumps
                            continue
                        c = s0 + 1 - .4 * (g - 1) - bend
                        if c > s:
                            s, prev = c, (k - g, j, kk, jj, gg)
                    if s < 0:
                        continue
                    best.setdefault((k, i), {})[(k - g, j, g)] = (s, v)
                    back[(k, i, k - g, j, g)] = prev
    ends = sorted(((s, k, i, *key) for (k, i), d in best.items() for key, (s, v) in d.items() if s > 8), reverse=True)     # a short weak chain is a flag or a shirt
    for s, k, i, kk, jj, g in ends[:4000]:
        L = [(k, i), (kk, jj)]
        prev = back[(k, i, kk, jj, g)]
        while prev:
            k0, j0, kk, jj, gg = prev
            L.append((kk, jj))
            prev = back[(k0, j0, kk, jj, gg)]
        p = np.array([(B[k][0], *B[k][1][i][:2]) for k, i in L[::-1]])
        if len(p) >= 6 and np.ptp(p[:, 1:], axis=0).max() >= 120:      # a chain that hardly moves is a shirt, not the ball
            return p, float(s)
    return np.zeros((0, 3)), 0.


def onward(p, more=.5):
    """The flight p with its smooth continuation for `more` seconds: the ball often disappears in front of a pale wall."""
    if len(p) < 6:
        return p
    q = p[-12:]
    f = np.polyfit(q[:, 0] - q[-1, 0], q[:, 1:], 2)
    t = np.arange(1, round(more * 30) + 1) / 30
    return np.vstack([p, np.c_[q[-1, 0] + t, f[0] * t[:, None] ** 2 + f[1] * t[:, None] + q[-1, 1:]]])


def net(p, tc, first=.5):
    """Moment after contact when the flight has its sharpest corner (ball meets net, wall or ground), or None. p from path().
    Speed just before and just after come from separate curves, so the ordinary slow bend of a flight does not count."""
    found = []
    for i in range(6, len(p) - 6):
        if p[i, 0] - tc >= first:
            v = [np.polyfit(q[:, 0] - p[i, 0], q[:, 1:], 2)[1] / 30 for q in (p[i - 6:i + 1], p[i:i + 7])]
            found.append((float(np.hypot(*(v[1] - v[0]))), float(p[i, 0] - tc)))
    return max(found)[1] if found and max(found)[0] > 2.5 else None
