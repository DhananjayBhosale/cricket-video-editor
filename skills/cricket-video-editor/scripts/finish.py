"""Join the segments: raw match sound at -15 LUFS, score strip, colour, mp4 with and without strip, contact sheet."""
import soundfile as sf
from concurrent.futures import ThreadPoolExecutor as Pool
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import resample_poly
from lib import *

db = lambda d: 10 ** (d / 20.)


def loudness(x=None, file=None):
    src = ["-i", file, "-map", "0:a"] if file else ["-f", "f32le", "-ac", "2", "-ar", str(SR), "-i", "-"]
    e = run(["ffmpeg", "-hide_banner", "-nostats", *src, "-af", "ebur128=peak=true:framelog=quiet", "-f", "null", "-"],
            input=None if file else x.astype(np.float32).tobytes()).stderr.decode(errors="replace")
    e = e[e.rindex("Summary"):]
    g = lambda k: float(e[e.index(k) + len(k):].split()[0])
    return g("I:"), g("Peak:")


def limit(x, top):
    """True-peak limiter with 1.5 ms look-ahead and 60 ms release."""
    p = np.abs(resample_poly(x, 4, 1, axis=0)).max(1).reshape(-1, 4).max(1)
    g = -maximum_filter1d(-np.minimum(1, top / np.maximum(p, 1e-9)), 145)
    y, a, v = g.copy(), np.exp(-1 / (.06 * SR)), 1.
    for i in range(len(g)):
        v = min(g[i], 1 - (1 - v) * a)
        y[i] = v
    y = np.minimum(uniform_filter1d(y, 73), 1)
    return x * y[:, None], -20 * np.log10(y.min())


def mix(P, shots, J, wav):
    fade, X, noise = int(.015 * SR), [], []
    for s, j in zip(shots, J):
        x = sound(P, s["rec"], s["crack"] - j["oc"] / FPS, j["frames"] / FPS)
        X.append(x)
        noise.append(np.median(np.sqrt(np.convolve((x ** 2).mean(1), np.ones(4800) / 4800, "valid")[::2400])))
    for x, n in zip(X, noise):                                # level the background between shots, at most 6 dB
        x *= np.clip(np.median(noise) / n, db(-6), db(6))
        x[:fade] *= np.sin(np.linspace(0, np.pi / 2, fade))[:, None]
        x[-fade:] *= np.cos(np.linspace(0, np.pi / 2, fade))[:, None]
    M = np.concatenate(X)
    f = int(.35 * SR)
    M[-f:] *= np.cos(np.linspace(0, np.pi / 2, f))[:, None]
    g = -15. - loudness(M)[0]
    for _ in range(6):
        y, cut = limit(M * db(g), db(-1.5))
        L = loudness(y)
        g += -15. - L[0]
        if abs(-15. - L[0]) < .1:
            break
    sf.write(wav, y.astype(np.float32), SR, subtype="FLOAT")
    say(f"  sound: {L[0]:.1f} LUFS, peak {L[1]:.1f} dBTP, limiter at most {cut:.1f} dB")


def strip_of(P, s, j):
    """Pictures of the ready-made score strip for one shot, read from the strip video (same clock as the recording + offset)."""
    c = P.c["strip"]
    x, y, w, h = c["crop"]
    off, f = c.get("offset", {}).get(s["rec"], 0.), P.path(c["video"])
    a, b = j["t"][0] - .3 + off, j["t"][-1] + 1.2 + off
    p = pts(P, None, a, b, file=f)
    q = run(["ffmpeg", "-nostdin", "-v", "error", "-threads", "6", "-ss", f"{p[0] - .008:.4f}", "-i", f, "-map", "0:v:0", "-fps_mode", "passthrough",
             "-vf", f"crop={w}:{h}:{x}:{y},format=bgr24", "-frames:v", str(len(p)), "-f", "rawvideo", "-"]).stdout
    X = np.frombuffer(q, np.uint8).reshape(-1, h, w, 3)
    return X, p[:len(X)] - off


def strips(P, shots, J, note):
    """Yield one BGRA strip picture per output frame. The score changes when the ball meets the net / just after the catch."""
    c = P.c["strip"]
    w, h = c["crop"][2:]
    H, x0 = h + 144, (2 * OW - w) // 2
    rd = lambda k: cv2.imread(P.path(c[k]), -1) if c.get(k) else None
    mask, shadow = rd("mask"), rd("shadow")
    mask = np.ones((h, w)) if mask is None else (mask if mask.ndim == 2 else mask[..., -1]) / 255.
    al = np.zeros((H, 2 * OW))
    if shadow is not None:
        q = shadow[..., 3][:H] / 255.
        al[:q.shape[0], x0 - 60:x0 - 60 + q.shape[1]] = q
    for s, j in zip(shots, J):
        X, tt = strip_of(P, s, j)
        ev = s["contact"] + (s["net"] if s["kind"] == "bat" else s["catch"] + .35)
        d = np.abs(np.diff(X[:, ::4, ::4].astype(int), axis=0)).mean((1, 2, 3))
        k = int(d.argmax()) + 1
        shift = max(0., float(tt[k]) - ev + .02) if d.max() > 1.5 else 0.
        note.append((s, X[0], X[-1], d.max() > 1.5))
        last = None
        for t in j["t"]:
            k = int(np.argmin(abs(tt - (t + shift if t >= ev else t))))
            if last is None or last[0] != k:
                m = np.zeros((H, 2 * OW))
                m[60:60 + h, x0:x0 + w] = mask
                col = np.zeros((H, 2 * OW, 3))
                col[60:60 + h, x0:x0 + w] = X[k]
                q = cv2.resize(np.dstack([col * m[..., None], m + al * (1 - m)]), (OW, H // 2), interpolation=cv2.INTER_AREA)
                A = q[..., 3:]
                last = (k, np.dstack([np.where(A > 0, q[..., :3] / np.maximum(A, 1e-6), 0), A * 255]).round().clip(0, 255).astype(np.uint8).tobytes())
            yield last[1]


def encode(P, d, name, shots, J, with_strip, draft, note):
    n = sum(j["frames"] for j in J)
    lst = f"{d}/seg/list.txt"
    open(lst, "w").write("".join(f"file '{d}/seg/{s['id']}.mkv'\n".replace("\\", "/") for s in shots))
    o = f"{d}/out/{name}{'' if with_strip else '-notext'}{'-draft' if draft else ''}.mp4"
    c = ["ffmpeg", "-y", "-v", "error", "-r", FPS, "-f", "concat", "-safe", "0", "-i", lst]
    tail = f"{'scale=540:960,' if draft else ''}format=yuv420p,setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709[v]"
    sat = f"eq=saturation={P.c.get('saturation', 1.2)}"                 # match picture only, never the strip
    if with_strip:
        c += ["-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{OW}x{(P.c['strip']['crop'][3] + 144) // 2}", "-r", FPS, "-i", "-"]
        fc = f"[1:v]scale=out_color_matrix=bt709:out_range=tv,format=yuva420p[c];[0:v]{sat}[p];[p][c]overlay=0:{P.c['strip'].get('y', 1420)}:format=yuv420,{tail}"
    else:
        fc = f"[0:v]{sat},{tail}"
    c += ["-i", f"{d}/sound.wav", "-filter_complex", fc, "-map", "[v]", "-map", "2:a" if with_strip else "1:a", "-c:v", "libx264"]
    c += ["-preset", "veryfast", "-crf", "20"] if draft else ["-preset", "slow", "-crf", "15", "-maxrate", "22M", "-bufsize", "30M"]
    c += ["-profile:v", "high", "-level:v", "4.2", "-pix_fmt", "yuv420p", "-g", "60", "-r", FPS, "-threads", "6", "-color_range", "tv", "-colorspace", "bt709",
          "-color_primaries", "bt709", "-color_trc", "bt709", "-c:a", "aac", "-b:a", "320k"]
    c += ["-aac_ms", "0"] if b"aac_ms" in run(["ffmpeg", "-hide_banner", "-h", "encoder=aac"]).stdout else []
    c += ["-ar", SR, "-movflags", "+faststart", "-frames:v", n, o]
    q = pipe(c, stdin=subprocess.PIPE if with_strip else subprocess.DEVNULL)
    if with_strip:
        for b in strips(P, shots, J, note):
            q.stdin.write(b)
        q.stdin.close()
    if q.wait():
        stop("encode failed: " + o)
    say(f"  {o}  {n / FPS:.2f} s, {os.path.getsize(o) / 1e6:.1f} MB")
    return o


def finish(P, d, name, shots, draft=False):
    J = [json.load(open(f"{d}/seg/{s['id']}.json")) for s in shots]
    for q in ("out", "sheets"):
        os.makedirs(f"{d}/{q}", exist_ok=True)
    mix(P, shots, J, f"{d}/sound.wav")
    note = []
    with Pool(2) as ex:
        o = list(ex.map(lambda k: encode(P, d, name, shots, J, k, draft, note), ([True, False] if P.c.get("strip") else [False])))
    if note:
        T = []
        for s, a, b, changed in note:
            for k, im in (("start", a), ("end", b)):
                q = cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA)
                T.append(np.vstack([label(np.zeros((30, q.shape[1], 3), np.uint8), f"{s['id']} {k}: {s.get('what', '')}{'' if changed else '  STRIP DID NOT CHANGE'}", .5), q]))
        save(f"{d}/sheets/strips.jpg", tile(T, 2))
    step = 8 if any(s["kind"] == "catch" for s in shots) else 15
    r = run(["ffmpeg", "-nostdin", "-v", "error", "-i", o[0], "-vf", f"select='not(mod(n,{step}))',scale=270:480:flags=area,format=bgr24",
             "-fps_mode", "passthrough", "-f", "rawvideo", "-"]).stdout
    X = np.frombuffer(r, np.uint8).reshape(-1, 480, 270, 3)
    save(f"{d}/sheets/{name}-sheet.jpg", tile([label(x.copy(), f"{i * step / FPS:.2f}", .5) for i, x in enumerate(X)], 8 if step > 8 else 10))
