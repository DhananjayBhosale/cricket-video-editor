"""Measured checks of the finished files and the identity proof sheet."""
from scipy.signal import butter, correlate, sosfiltfilt
from finish import loudness
from lib import *


def pcm(f):
    return np.frombuffer(run(["ffmpeg", "-nostdin", "-v", "error", "-i", f, "-map", "0:a", "-ac", "2", "-ar", SR, "-f", "f32le", "-"]).stdout,
                         np.float32).reshape(-1, 2).astype(float)


def check(P, d, name, shots):
    J = [json.load(open(f"{d}/seg/{s['id']}.json")) for s in shots]
    start = np.concatenate([[0], np.cumsum([j["frames"] for j in J])])
    bad = []

    def test(ok, text):
        say(("  ok    " if ok else "  FAIL  ") + text)
        if not ok:
            bad.append(text)

    test(len({(s["rec"], round(s["contact"])) for s in shots}) == len(shots), "no ball is used twice")
    clean = f"{d}/out/{name}-notext.mp4"
    for f in ([f"{d}/out/{name}.mp4"] if P.c.get("strip") else []) + [clean]:
        say(os.path.basename(f))
        v, a = json.loads(run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", f]).stdout)["streams"][:2]
        test((v["width"], v["height"], v["r_frame_rate"], v["pix_fmt"], v.get("color_space"), v.get("color_range")) == (OW, OH, f"{FPS}/1", "yuv420p", "bt709", "tv"),
             f"{v['width']}x{v['height']} {v['r_frame_rate']} {v['pix_fmt']} {v.get('color_space')}/{v.get('color_range')}")
        r = run(["ffmpeg", "-nostdin", "-v", "error", "-i", f, "-map", "0:v", "-vf", "scale=270:480:flags=area,format=gray", "-fps_mode", "passthrough", "-f", "rawvideo", "-"])
        X = np.frombuffer(r.stdout, np.uint8).reshape(-1, 480, 270).astype(np.int16)
        test(not r.stderr and len(X) == start[-1], f"decodes cleanly, {len(X)} frames of {start[-1]}")
        test(X.mean((1, 2)).min() > 16, f"no black frame (darkest mean {X.mean((1, 2)).min():.0f})")
        q = np.abs(np.diff(X, axis=0))[:, :340].mean((1, 2))
        test(q.min() > .15, f"no repeated frame (smallest change {q.min():.2f})")
        L = loudness(file=f)
        test(abs(L[0] + 15) <= .5 and L[1] <= -1, f"{L[0]:.1f} LUFS, true peak {L[1]:.1f} dBTP")
        x, y = pcm(f"{d}/sound.wav"), pcm(f)
        n = min(len(x), len(y), SR * 10) - 4800
        lag = int(np.argmax(correlate(y[:n + 4800].sum(1), x[4800:n].sum(1), "valid"))) - 4800
        n = min(len(x), len(y)) - 4800
        e = 10 * np.log10((x[2400:n] ** 2).mean() / max(((y - np.pad(x, ((0, max(0, len(y) - len(x))), (0, 0)))[:len(y)])[2400:n] ** 2).mean(), 1e-20))
        test(lag == 0 and e > 25, f"AAC keeps the mix: lag {lag} samples, accuracy {e:.0f} dB")
    say("motion and sound of each shot")
    y = sosfiltfilt(butter(4, 1500, "hp", fs=SR, output="sos"), pcm(clean).mean(1))
    en = np.convolve(y ** 2, np.ones(48) / 48, "same")
    for s, j, a in zip(shots, J, start):
        c = int((a + j["oc"]) / FPS * SR)
        w = en[max(0, c - 4800):c + 4800]
        k = int(w.argmax())
        on = np.flatnonzero(w[:k + 1] > w[k] * .25)
        ms = 1000 * (on[on > k - 480][0] - min(c, 4800)) / SR
        W = np.array(j["win"])
        z = np.diff(np.log(W[:, 2])) * 100
        pan = np.diff(W[:, :2], axis=0) * OW / W[1:, 2:3]
        limit_ = (2.5, 20) if s["kind"] == "bat" else (13, 90)
        test(abs(ms) <= 20, f"{s['id']}: crack {ms:+.0f} ms from the picture contact")
        test(abs(z).max() <= limit_[0] and abs(pan).max() <= limit_[1],
             f"{s['id']}: zoom at most {abs(z).max():.1f} %/frame, pan at most {abs(pan).max():.0f} px/frame (steps {abs(np.diff(z)).max():.2f} %, {abs(np.diff(pan, axis=0)).max():.1f} px)")
    proof(P, d, name, shots, J, start)
    say("RESULT: " + ("all measured checks passed" if not bad else f"{len(bad)} FAILED"))
    say("Now look at proof.jpg (same person in every row?), strips.jpg (score right?) and the sheet (phone numbers unreadable?).")
    return not bad


def proof(P, d, name, shots, J, start):
    """Per shot: the reference pictures of the player, then the finished picture round the moment that matters."""
    rows = []
    for s, j, a in zip(shots, J, start):
        if s["kind"] == "bat":
            ks = [int(j["oc"]) + q for q in (-12, -6, 0, 6, 14, 24, 34)]
        else:
            m = int(np.argmin(abs(np.array(j["t"]) - s["contact"] - s["catch"])))
            ks = [m + q for q in (-14, -10, -7, -4, -2, 0, 2, 4, 7, 10, 14, 20, 28, 36)]
        ks = [min(max(0, k), j["frames"] - 1) for k in ks]
        sel = "+".join(f"eq(n,{a + k})" for k in sorted(set(ks)))
        crop = "crop=1000:1200:40:480,scale=300:360" if s["kind"] == "bat" else "crop=800:960:140:480,scale=300:360"
        X = run(["ffmpeg", "-nostdin", "-v", "error", "-i", f"{d}/out/{name}-notext.mp4", "-vf", f"select='{sel}',{crop}:flags=area,format=bgr24",
                 "-fps_mode", "passthrough", "-f", "rawvideo", "-"]).stdout
        X = np.frombuffer(X, np.uint8).reshape(-1, 360, 300, 3)
        T = [label(x.copy(), f"{s['id']} {(a + k) / FPS:.2f}s", .5) for x, k in zip(X, sorted(set(ks)))]
        ref = cv2.imread(P.path(s["ref"])) if s.get("ref") else None
        ref = np.zeros((360, 300, 3), np.uint8) if ref is None else cv2.resize(ref, (300, 360))
        for i in range(0, len(T), 7):
            q = [label(ref.copy(), "REFERENCE", .5, col=(80, 255, 80))] + T[i:i + 7]
            rows.append(np.hstack(q + [np.zeros_like(ref)] * (8 - len(q))))
    save(f"{d}/sheets/proof.jpg", np.vstack(rows))
