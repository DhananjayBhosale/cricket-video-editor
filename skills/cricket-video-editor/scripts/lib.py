"""Shared parts: project config, clocks, native frame reading, levelling, person detection, appearance, sheets."""
import json, math, os, subprocess, sys
from pathlib import Path
from threading import Lock
import cv2
import numpy as np

cv2.setNumThreads(4)
FPS, OW, OH, SR = 30, 1080, 1920, 48000
LOW = {"creationflags": 0x4000} if os.name == "nt" else {}      # below-normal priority
if os.name != "nt":
    os.nice(10)


def say(*x):
    print(*x, flush=True)


def stop(msg):
    raise SystemExit("STOP: " + msg)


def run(cmd, **kw):
    """Run one program with a fixed argument list (never through a shell) and collect its output."""
    return subprocess.run([str(c) for c in cmd], capture_output=True, **{**LOW, **kw})


def pipe(cmd, **kw):
    """Start one program the same way, to stream pictures into it or out of it."""
    return subprocess.Popen([str(c) for c in cmd], **{**LOW, **kw})


# ---------------------------------------------------------------- project
class Project:
    """A work folder with project.json. All paths in it may be absolute or relative to the folder."""

    def __init__(self, folder):
        self.dir = Path(folder).resolve()
        f = self.dir / "project.json"
        if not f.exists():
            stop(f"{f} is missing. Run: clips.py -p FOLDER new --rec NAME=FILE")
        self.c = json.loads(f.read_text(encoding="utf-8"))

    def path(self, p):
        return str(p if os.path.isabs(str(p)) else self.dir / p)

    def out(self, *parts):
        p = self.dir.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return str(p)

    def rec(self, r):
        if r not in self.c["recordings"]:
            stop(f"recording {r!r} is not in project.json")
        return self.c["recordings"][r]

    def file(self, r):
        return self.path(self.rec(r)["file"])

    def size(self, r):
        return tuple(self.rec(r).get("size", (2160, 3840)))

    def view(self, r, t):
        """Camera set-up at time t: rotation, wide window, crease. A phone that is moved gets a second entry in "views"."""
        v = [x for x in self.rec(r)["views"] if x.get("from", 0) <= t]
        return v[-1]

    def delay(self, r, t):
        """Seconds that the sound of an event lies after its picture (a clock drift, so it grows with time)."""
        pts_ = self.rec(r).get("delay") or [[0, 0]]
        return float(np.interp(t, [p[0] for p in pts_], [p[1] for p in pts_]))

    def balls(self):
        f = self.c.get("balls")
        if not f:
            return []
        import csv
        with open(self.path(f), encoding="utf-8-sig", newline="") as h:
            rows = list(csv.DictReader(h))
        for b in rows:
            b["time"], b["runs"] = float(b["time"]), int(b["runs"] or 0)
        return rows


def slug(s):
    return "-".join("".join(c.lower() if c.isalnum() else " " for c in s).split())


# ---------------------------------------------------------------- frames
def pts(P, r, a, b, file=None):
    """Real picture times between a and b (phone video has no constant frame rate)."""
    o = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-read_intervals", f"{max(0, a - 3)}%{b + 2}",
             "-show_entries", "packet=pts_time", "-of", "csv=p=0", file or P.file(r)], text=True).stdout
    p = np.array(sorted({float(x.split(",")[0]) for x in o.split() if x.strip(",")}))
    p = p[(p >= a - 1e-4) & (p <= b + 1e-4)]
    if not len(p):
        stop(f"no frames in {r} between {a:.2f} and {b:.2f}")
    return p


def frames(P, r, a, b, crop=None, scale=1.0):
    """Yield (time, BGR picture) for every native frame, upright, in the camera's own colours. crop = x, y, w, h."""
    W, H = P.size(r)
    p = pts(P, r, a, b)
    x, y, w, h = crop or (0, 0, W, H)
    ow, oh = round(w * scale / 2) * 2, round(h * scale / 2) * 2
    vf = (f"crop={w}:{h}:{x}:{y}," if crop else "") + \
        f"scale={ow}:{oh}:in_color_matrix=bt709:in_range=tv:flags={'area' if scale < 1 else 'bicubic'}+accurate_rnd+full_chroma_int,format=bgr24"
    q = pipe(["ffmpeg", "-nostdin", "-v", "error", "-threads", "6", "-ss", f"{p[0] - .008:.4f}", "-i", P.file(r),
              "-map", "0:v:0", "-fps_mode", "passthrough", "-vf", vf, "-frames:v", len(p), "-f", "rawvideo", "-"],
             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        for t in p:
            buf = q.stdout.read(ow * oh * 3)
            if len(buf) < ow * oh * 3:
                break
            yield float(t), np.frombuffer(buf, np.uint8).reshape(oh, ow, 3)
    finally:
        q.stdout.close()
        q.wait()


def sound(P, r, a, dur):
    """Stereo sound from time a on the sound clock."""
    x = run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{max(0, a):.5f}", "-i", P.file(r), "-t", f"{dur:.5f}", "-vn",
             "-map", "0:a:0", "-ac", "2", "-ar", SR, "-f", "f32le", "-"]).stdout
    x = np.frombuffer(x, np.float32).reshape(-1, 2).astype(float)
    n = round(dur * SR)
    return np.vstack([x, np.zeros((max(0, n - len(x)), 2))])[:n]


def crack(P, r, t, win=0.6):
    """Loudest bat-like click (1.5-7 kHz) near picture time t: (start on the sound clock, dB above the median)."""
    from scipy.signal import butter, sosfiltfilt
    a = t + P.delay(r, t) - win - .3
    y = sosfiltfilt(butter(3, [1500, 7000], "band", fs=SR, output="sos"), sound(P, r, a, 2 * win + .6).mean(1))
    e = 20 * np.log10(np.sqrt(np.convolve(y * y, np.ones(48) / 48, "same")) + 1e-9)
    i0, i1 = int(.3 * SR), int((.3 + 2 * win) * SR)
    k = i0 + int(e[i0:i1].argmax())
    on = np.flatnonzero(e[k - 480:k + 1] > e[k] - 6)[0] + k - 480
    return a + on / SR, float(e[k] - np.median(e))


# ---------------------------------------------------------------- levelled coordinates
# "Levelled" = full-size picture turned about its centre so that the horizon is straight. All windows and points use it.
def rot(P, r, t):
    a = math.radians(P.view(r, t)["rotation"])
    return math.cos(a), math.sin(a)


def to_level(P, r, t, x, y):
    (c, s), (W, H) = rot(P, r, t), P.size(r)
    x, y = np.asarray(x, float) - W / 2, np.asarray(y, float) - H / 2
    return c * x - s * y + W / 2, s * x + c * y + H / 2


def to_raw(P, r, t, x, y):
    (c, s), (W, H) = rot(P, r, t), P.size(r)
    x, y = np.asarray(x, float) - W / 2, np.asarray(y, float) - H / 2
    return c * x + s * y + W / 2, -s * x + c * y + H / 2


def matrix(P, r, t, cx, cy, w, ow=OW, oh=OH):
    """raw picture -> output window of width w round the levelled point (cx, cy)"""
    (c, s), (W, H) = rot(P, r, t), P.size(r)
    z, X0, Y0 = ow / w, cx - w / 2, cy - w * oh / ow / 2
    A = np.array([[c, -s, W / 2 - c * W / 2 + s * H / 2], [s, c, H / 2 - s * W / 2 - c * H / 2]])
    M = z * A
    M[:, 2] -= [X0 * z, Y0 * z]
    M[:, 2] += M[:, :2] @ [.5, .5] - .5                       # pixel centres
    return M


def margin(P, r, t, cx, cy, w, ratio=OH / OW):
    """Smallest distance from the window's corners to the picture edge; negative = the window leaves the picture."""
    W, H = P.size(r)
    dx, dy = np.array([-1, 1, -1, 1]) * w / 2, np.array([-1, -1, 1, 1]) * w * ratio / 2
    x, y = to_raw(P, r, t, cx + dx, cy + dy)
    return float(min(x.min(), y.min(), (W - x).min(), (H - y).min()))


def crop_level(P, r, t, im, cx, cy, w, ow, oh, off=(0, 0)):
    M = matrix(P, r, t, cx, cy, w, ow, oh)
    M[:, 2] += M[:, :2] @ np.array(off, float)
    return cv2.warpAffine(im, M, (ow, oh), flags=cv2.INTER_AREA if w > ow else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------- sheets
def label(im, text, z=.6, at=(6, 22), col=(0, 255, 255)):
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (2, 2)):    # a thicker pen would change the letter widths
        cv2.putText(im, text, (at[0] + dx, at[1] + dy), 0, z, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(im, text, at, 0, z, col, 1, cv2.LINE_AA)
    return im


def tile(T, cols):
    T = list(T)
    T += [np.zeros_like(T[0])] * (-len(T) % cols)
    return np.vstack([np.hstack(T[i:i + cols]) for i in range(0, len(T), cols)])


def save(path, im, q=86):
    cv2.imwrite(str(path), im, [1, q])
    say("  sheet:", path)


# ---------------------------------------------------------------- people
class Eyes:
    """YOLOX person boxes and, for each box, an appearance vector: clothes colour per body part + re-identification embedding."""

    def __init__(self, P):
        m = P.c.get("models", {})
        f = P.path(m.get("person", "models/yolox_s.onnx"))
        if not os.path.exists(f):
            stop(f"person model missing: {f} (see references/setup.md)")
        self.net, self.lock = cv2.dnn.readNet(f), Lock()                # a network can serve one thread at a time
        g = m.get("reid")                                              # null: compare clothes colours only
        if g and not os.path.exists(P.path(g)):
            stop(f"re-identification model missing: {P.path(g)} (see references/setup.md, or set it to null)")
        self.reid = cv2.dnn.readNet(P.path(g)) if g else None
        G = []
        for s in (8, 16, 32):
            yy, xx = np.meshgrid(np.arange(640 // s), np.arange(640 // s), indexing="ij")
            G.append(np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, s)], 1))
        self.G = np.concatenate(G).astype(np.float32)

    def people(self, im, conf=.3):
        """[x, y, w, h, confidence] of people in one picture (any size; made to fit 640)."""
        h, w = im.shape[:2]
        z = 640 / max(h, w)
        pad = np.full((640, 640, 3), 114, np.uint8)
        q = cv2.resize(im, (round(w * z), round(h * z)), interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR)
        pad[:q.shape[0], :q.shape[1]] = q
        with self.lock:
            self.net.setInput(cv2.dnn.blobFromImage(pad, 1.0, (640, 640), swapRB=False))
            o = self.net.forward()[0].copy()
        G = self.G
        xy, wh = (o[:, :2] + G[:, :2]) * G[:, 2:], np.exp(o[:, 2:4]) * G[:, 2:]
        c = o[:, 4] * o[:, 5]
        k = c > conf
        b = np.c_[xy[k] - wh[k] / 2, wh[k]] / z
        i = np.array(cv2.dnn.NMSBoxes(b.tolist(), c[k].tolist(), conf, .6), int).ravel()
        return np.c_[b[i], c[k][i]] if len(i) else np.zeros((0, 5))

    def look(self, im, box, embed=True):
        """Appearance of one person: dict(colour, embed)."""
        x, y, w, h = [int(round(v)) for v in box[:4]]
        x, y = max(0, x), max(0, y)
        c = im[y:y + max(8, h), x:x + max(6, w)]
        if c.size == 0:
            return None
        q = cv2.cvtColor(cv2.resize(c, (32, 96), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
        part = lambda a, b, l=8, r=24: np.median(q[a:b, l:r].reshape(-1, 3), 0)
        colour = np.concatenate([part(16, 42), part(48, 68), part(68, 88, 6, 26)])       # top, thighs, shins; no head, no face
        e = None
        if embed and self.reid is not None:
            b = cv2.resize(c, (128, 256)).astype(np.float32)[..., ::-1] / 255
            b = (b - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
            with self.lock:
                self.reid.setInput(b.transpose(2, 0, 1)[None].astype(np.float32))
                e = self.reid.forward().ravel().copy()
            e = e / (np.linalg.norm(e) + 1e-9)
        return dict(colour=colour, embed=e)


def alike(a, refs, colour_only=False):
    """0..1 likeness of one appearance to the closest reference pictures. Light differs between crease and far end, so
    lightness counts less than hue, and the embedding counts when it exists."""
    if a is None or not refs:
        return 0.0
    out = []
    for r in refs:
        d = (a["colour"] - np.array(r["colour"])).reshape(-1, 3)
        dist = np.sqrt((.5 * d[:, 0]) ** 2 + d[:, 1] ** 2 + d[:, 2] ** 2)
        s = float(np.exp(-(np.array([.5, .3, .2]) * dist).sum() / 18))
        if not colour_only and a["embed"] is not None and r.get("embed") is not None:
            s = .5 * s + .5 * float(np.clip((a["embed"] @ np.array(r["embed"]) - .2) / .6, 0, 1))
        out.append(s)
    return float(np.mean(sorted(out)[-3:]))
