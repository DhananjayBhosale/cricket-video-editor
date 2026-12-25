"""Who is where: appearance refs at the crease, and the path of one fielder at the far end with a confidence value."""
import numpy as np
from ball import onward
from lib import *

STEP = 4                     # look at every 4th native frame (0.13 s)


def batter(P, eyes, r, t, back=.35):
    """The person at the crease just before contact (picture clock): (full-height crop, box in the crop, picture) or None."""
    cx, cy, h = P.view(r, t)["crease"]                  # feet centre and body height of a batter, levelled
    w = round(h * 1.3)
    best = None
    for _, im in frames(P, r, t - back, t - back + .04):
        c = crop_level(P, r, t, im, cx, cy - h * .45, w, w, round(w * 1.1))
        for b in eyes.people(c):
            foot = np.array([b[0] + b[2] / 2 - w / 2, b[1] + b[3] - (w * .55 + h * .45)])
            if b[3] < .45 * h:
                continue
            d = float(np.hypot(*foot)) / h - .3 * b[4]
            if best is None or d < best[0]:
                best = (d, c, b)
        break
    return best and (best[1], best[2])


def scan_far(P, eyes, r, a, b, refs=None):
    """People at the far end on every STEP-th native frame: list of (time, boxes n x 5 raw coordinates, appearances).
    The slow embedding is made only for people whose clothes colour is near the reference (for all when refs is None)."""
    W, H = P.size(r)
    y0, y1 = [int(v) // 2 * 2 for v in P.view(r, a)["far"]]
    n = y1 - y0                                          # square tiles, so that small figures stay large for the detector
    xs = np.unique(np.linspace(0, W - n, int(np.ceil((W - n) / (n * .85))) + 1).round().astype(int))
    out = []
    for k, (t, im) in enumerate(frames(P, r, a, b, crop=(0, y0, W, n))):
        if k % STEP:
            continue
        B = [np.c_[q[:, 0] + x, q[:, 1:]] for x in xs if len(q := eyes.people(im[:, x:x + n], .25))]
        B = np.concatenate(B) if B else np.zeros((0, 5))
        i = np.array(cv2.dnn.NMSBoxes(B[:, :4].tolist(), B[:, 4].tolist(), .25, .55), int).ravel() if len(B) else []
        B = B[i] if len(i) else B[:0]
        L = [eyes.look(im, q, embed=refs is None) for q in B]
        if refs is not None:
            for j in np.argsort([-alike(v, refs, colour_only=True) for v in L])[:8]:
                L[j] = eyes.look(im, B[j])
        B[:, 1] += y0
        out.append((t, B, L))
    return out


def arrival(q, flight):
    """(0..1, time): how well the ball ends in the hands of the person with path q, and when it gets there."""
    if flight is None or len(flight) < 6:
        return 0., None
    p = onward(flight)
    p = p[p[:, 0] >= flight[-1, 0] - .17]                 # only the end counts: a ball also flies past other people
    x, y, h = [np.interp(p[:, 0], q[:, 0], q[:, k]) for k in (1, 2, 4)]
    d = np.maximum(0, np.abs(p[:, 1] - x) / h - .15) ** 2 + (np.maximum(0, np.abs(p[:, 2] - y + .35 * h) / h - .25)) ** 2
    k = int(np.argmin(d + .02 * np.arange(len(d)) / 30))
    return float(np.exp(-d[k] / .25 ** 2)), float(p[k, 0])


def follow(P, r, R, refs, flight=None):
    """All possible movements through the scan R, best first: list of dict(path, score, look, ball, at, moved, cover).
    A movement is a smooth chain of person boxes. The score joins likeness to the refs with the ball reaching his hands."""
    K = []
    for t, B, L in R:
        x, y = to_level(P, r, t, B[:, 0] + B[:, 2] / 2, B[:, 1] + B[:, 3] / 2)
        s = np.array([alike(v, refs) if v and (v["embed"] is not None or all(r.get("embed") is None for r in refs)) else .6 * alike(v, refs, True) for v in L])
        K.append((t, np.c_[x, y, B[:, 2:4]], s))
    end = None if flight is None or len(flight) < 6 else flight[-1]
    tracks = []
    # start chains at the time that matters (ball arrives), or in the middle, then follow each one both ways
    m = int(np.argmin([abs(k[0] - end[0]) for k in K])) if end is not None else len(K) // 2
    for i0 in np.argsort(-K[m][2]):
        path = {m: i0}
        for order in (range(m + 1, len(K)), range(m - 1, -1, -1)):
            pos, vel, hgt, tt, look = K[m][1][i0, :2], np.zeros(2), K[m][1][i0, 3], K[m][0], K[m][2][i0]
            for k in order:
                t, b, s = K[k]
                dt = t - tt
                if abs(dt) > .6 or not len(b):
                    break
                d = np.hypot(*(b[:, :2] - pos - vel * dt).T) / hgt
                c = d + .8 * np.abs(np.log(b[:, 3] / hgt)) + .8 * np.abs(s - look)
                j = int(c.argmin())
                if c[j] > .28 + 1.2 * abs(dt):
                    continue
                vel = .5 * vel + .5 * (b[j, :2] - pos) / dt
                pos, hgt, tt, look = b[j, :2], .7 * hgt + .3 * b[j, 3], t, .7 * look + .3 * s[j]
                path[k] = j
        ks = sorted(path)
        q = np.array([[K[k][0], *K[k][1][path[k]]] for k in ks])
        look = float(np.median([K[k][2][path[k]] for k in ks]))
        near, at = arrival(q, flight)
        moved = float(np.hypot(*(q[:, 1:3] - q[0, 1:3]).T).max() / np.median(q[:, 4]))
        cover = len(ks) / len(K)
        tracks.append(dict(path=q, look=look, ball=near, at=at, moved=moved, cover=cover,
                           score=look + .6 * near * float(np.clip((look - .1) / .2, 0, 1)) + .2 * min(1, moved / 1.5) + .1 * cover))
    tracks.sort(key=lambda d: -d["score"])
    return tracks


def confidence(tracks, flight=None):
    """(0..1, reasons). High only when the ball ends in his hands and nobody else is nearly as good; capped at 0.5 otherwise."""
    a, why = tracks[0], []
    q, hh = a["path"], np.median(a["path"][:, 4])
    apart = lambda b: np.hypot(*(b["path"][:, 1:3].mean(0) - q[:, 1:3].mean(0)))
    rival = next((b for b in tracks[1:] if apart(b) > .5 * hh), None)
    lead = a["score"] - rival["score"] if rival else .3
    if flight is None or len(flight) < 6:
        why.append("ball not followed")
    elif a["ball"] < .4:
        why.append("the ball does not end at him")
    if lead < .15:
        why.append("another person is nearly as good")
    if a["look"] < .25:
        why.append("he does not look like the reference")
    c = .45 * np.clip(lead / .3, 0, 1) + .35 * a["ball"] + .2 * a["cover"]
    return round(float(min(c, .5) if why else c), 2), why
