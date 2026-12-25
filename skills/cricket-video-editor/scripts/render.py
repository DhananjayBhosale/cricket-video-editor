"""One story shot -> lossless 1080x1920 segment without text, plus a json log of every output frame."""
import shutil, tempfile
from scipy.ndimage import gaussian_filter1d
from lib import *

_g = np.linspace(0, 1, 2001)
_v = np.where(_g < .4, .5 - .5 * np.cos(np.pi * _g / .4), np.where(_g > .6, .5 - .5 * np.cos(np.pi * (1 - _g) / .4), 1.))
_c = np.concatenate([[0], np.cumsum((_v[1:] + _v[:-1]) / 2)])
ramp = lambda u: np.interp(np.clip(u, 0, 1), _g, _c / _c[-1])        # smooth start and end, even speed between
ease = lambda u: (lambda u: u * u * u * (u * (6 * u - 15) + 10))(np.clip(u, 0, 1))


def inside(P, r, t, win):
    """Move a window the least amount towards the picture centre so that it stays inside the picture."""
    x, y, w = win
    W, H = P.size(r)
    for _ in range(400):
        if margin(P, r, t, x, y, w) >= 2:
            return x, y, w
        x, y = x + np.sign(W / 2 - x) * min(4, abs(W / 2 - x)), y + np.sign(H / 2 - y) * min(4, abs(H / 2 - y))
    stop(f"window {win} is too wide for this picture")


def held(P, s, p, pos):
    """A window that never moves: positions, windows, times and the output frame of the hit."""
    t = np.interp(pos, np.arange(len(p)), p)
    win = np.repeat([inside(P, s["rec"], s["contact"], s["still"])], len(pos), 0).astype(float)
    return pos, win, t, float(np.interp(s["contact"], t, np.arange(len(pos))))


def timeline(P, s):
    """Which native frame (fractions = in-between pictures) and which window belongs to every output frame."""
    r, tc = s["rec"], s["contact"]
    if s["kind"] == "bat":
        p = pts(P, r, tc - s["pre"] - .5, tc + s["post"] + .5)
        kc = int(np.argmin(abs(p - tc)))
        n0 = round(s["pre"] * FPS)
        pos = np.arange(kc - n0, kc - n0 + round((s["pre"] + s["post"]) * FPS), dtype=float)
        if "still" in s:
            return p, *held(P, s, p, pos)
        a, b = np.array(s["from"], float), np.array(s["to"], float)
        z0, z1 = s.get("push", [0, 1.0])
        e = ease(((np.arange(len(pos)) - n0) / FPS - z0) / (z1 - z0))
        cx, cy = np.full(len(pos), b[0]), np.full(len(pos), b[1])
    else:
        p = pts(P, r, tc - s["pre"] - .5, tc + s["end"] + .5)
        kc = int(np.argmin(abs(p - tc)))
        ka, kb, ke = [int(np.argmin(abs(p - tc - x))) for x in (*s["slow"], s["end"])]
        pos = [float(k) for k in range(kc - round(s["pre"] * FPS), ka + 1)]
        x = ka + .75                                                 # 1.0 -> .75 -> .5 speed, and back
        pos += [x, x + .75]
        x += .75
        while x + .5 <= kb:
            x += .5
            pos.append(x)
        x += .75
        pos.append(x)
        x += .75
        if x != int(x):
            x = float(np.ceil(x)) if x - int(x) > .3 else float(int(x))
        while x <= ke:
            pos.append(x)
            x += 1
        pos = np.array(pos)
        if "still" in s:
            return p, *held(P, s, p, pos)
        dt = np.interp(pos, np.arange(len(p)), p) - tc
        g = np.arange(-1.5, s["end"] + 1.5, 1 / 300)
        f = lambda K, j: np.interp(dt, g, gaussian_filter1d(np.interp(g, [k[0] for k in K], [k[j] for k in K]), 27))   # 0.09 s
        none = [[0, 0]]
        cx = f(s["him"], 1) + f(s.get("lead") or none, 1)
        cy = f(s["him"], 2) + f(s.get("lift") or none, 1)
        a, b = np.array(s["from"], float), np.array([0, 0, s["w"]], float)
        o0, o1 = np.interp(s["zoom"], dt, np.arange(len(pos)))
        e = ramp((np.arange(len(pos)) - o0) / (o1 - o0))
    w = np.exp(np.log(a[2]) * (1 - e) + np.log(b[2]) * e)
    q = (w - b[2]) / (a[2] - b[2])
    win = np.stack([cx + (a[0] - cx) * q, cy + (a[1] - cy) * q, w], 1)
    win = np.array([inside(P, r, tc, v) for v in win])
    t = np.interp(pos, np.arange(len(p)), p)
    return p, pos, win, t, float(np.interp(tc, t, np.arange(len(pos))))


def resample(P, r, t, im, win, off=(0, 0)):
    k = 2 if win[2] > OW * 1.001 else 1                               # wide windows: 2x oversampled, then averaged down
    M = matrix(P, r, t, *win, OW * k, OH * k)
    M[:, 2] += M[:, :2] @ np.array(off, float)
    g = cv2.warpAffine(im, M, (OW * k, OH * k), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(g, (OW, OH), interpolation=cv2.INTER_AREA) if k == 2 else g


def between(P, r, t, a, b, f, win):
    """The picture at fraction f between two native frames, only for the area of the window: RIFE when set, else optical flow."""
    c = np.array([[0, 0], [OW, 0], [0, OH], [OW, OH]], float)
    M = matrix(P, r, t, *win)
    q = (c - M[:, 2]) @ np.linalg.inv(M[:, :2]).T
    (x0, y0), (x1, y1) = np.maximum(np.floor(q.min(0)).astype(int) - 32, 0) // 2 * 2, q.max(0).astype(int) + 34
    x1, y1 = x0 - (x0 - x1) // 32 * 32, y0 - (y0 - y1) // 32 * 32     # RIFE needs sizes in steps of 32
    A, B = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
    exe = P.c.get("rife")
    if exe:
        exe = P.path(exe)
        d = tempfile.mkdtemp(dir=os.path.dirname(P.out("tmp", "x")))
        fa, fb, fo = [f"{d}/{n}.png" for n in "abo"]
        cv2.imwrite(fa, A, [16, 1])
        cv2.imwrite(fb, B, [16, 1])
        q = run([exe, "-0", fa, "-1", fb, "-o", fo, "-m", "rife-v4.6", "-s", f"{f:.3f}", "-g", P.c.get("rife_gpu", -1), "-j", "1:4:1"],
                cwd=os.path.dirname(exe))
        im = cv2.imread(fo)
        shutil.rmtree(d, ignore_errors=True)
        if im is None:
            stop("RIFE failed: " + q.stderr.decode(errors="replace")[-300:])
    else:
        ga, gb = [cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) for v in (A, B)]
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        fw, bw = dis.calc(ga, gb, None), dis.calc(gb, ga, None)
        gx, gy = np.meshgrid(np.arange(A.shape[1], dtype=np.float32), np.arange(A.shape[0], dtype=np.float32))
        go = lambda im_, fl, k: cv2.remap(im_, (gx - k * fl[..., 0]).astype(np.float32), (gy - k * fl[..., 1]).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        im = cv2.addWeighted(go(A, fw, f), 1 - f, go(B, bw, 1 - f), f, 0)
    return im, (int(x0), int(y0))


def shot(P, s, out):
    r, tc = s["rec"], s["contact"]
    p, pos, win, t, oc = timeline(P, s)
    enc = pipe(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OW}x{OH}", "-r", str(FPS), "-i", "-",
                "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=bicubic+accurate_rnd+full_chroma_int,format=yuv420p",
                "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0", "-threads", "4", "-colorspace", "bt709",
                "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", out + ".mkv"], stdin=subprocess.PIPE)
    k0, k1 = int(pos[0]), int(np.ceil(pos[-1]))
    it = frames(P, r, p[k0] - .001, p[min(k1, len(p) - 1)] + .001)
    cur, prev, im = k0 - 1, None, None
    for x, w in zip(pos, win):
        while cur < int(np.ceil(x - 1e-6)):
            prev = im
            _, im = next(it)
            cur += 1
        f = x - int(x)
        if f < 1e-6:
            g = resample(P, r, tc, im, w)
        else:
            c, off = between(P, r, tc, prev, im, f, w)
            g = resample(P, r, tc, c, w, off)
        enc.stdin.write(g.tobytes())
    enc.stdin.close()
    if enc.wait():
        stop("segment encode failed")
    it.close()
    json.dump(dict(id=s["id"], shot=s, frames=len(pos), t=t.tolist(), pos=pos.tolist(), win=win.tolist(), oc=oc), open(out + ".json", "w"))
    say(f"  {s['id']}: {len(pos)} frames, {len(pos) / FPS:.2f} s, hit at frame {oc:.1f}, slow frames {int((np.diff(pos) < .99).sum())}")
