"""cricket-video-editor: short vertical batting and catching stories of one named player, one step at a time.

  python clips.py -p PROJECT auto PLAYER [--match M] [--kind bat|catch] [--mode compute|ai] [--seconds 14]   everything below in one go
  python clips.py -p PROJECT new --rec A=VIDEO [--rec B=VIDEO]     make project.json
  python clips.py -p PROJECT view A TIME                           level, crease, far end: check the settings on a picture
  python clips.py -p PROJECT sync A T1 T2 ..   |  A T1=PICTURE ..  measure how late the sound is
  python clips.py -p PROJECT find PLAYER [--match M] [--kind bat|catch] [--time A@123.4 ..]   hits, catches, numbered sheet
  python clips.py -p PROJECT profile PLAYER --match M --from ID,ID | --pictures A.jpg ..       what he looks like in one match
  python clips.py -p PROJECT identify PLAYER [--only ID,ID] [--choose ID=2]                    where he is, with confidence
  python clips.py -p PROJECT points A FROM TO [--at X,Y] [--w 500]  enlarged frames with a grid, to type points by hand
  python clips.py -p PROJECT plan STORY PLAYER --use ID,ID,..      story.json from the approved cut rules
  python clips.py -p PROJECT render STORY [ID,ID] | finish STORY [--draft] | check STORY
"""
import argparse, zlib
from lib import *


def cand_file(P, player):
    return P.out("work", slug(player), "candidates.json")


def load(f, default=None):
    return json.loads(Path(f).read_text(encoding="utf-8")) if os.path.exists(f) else default


def dump(f, x):
    Path(f).parent.mkdir(parents=True, exist_ok=True)
    Path(f).write_text(json.dumps(x, indent=1, ensure_ascii=False), encoding="utf-8")


def profile_file(P, player, match):
    return P.out("players", f"{slug(player)}-{slug(str(match))}.json")


def pairs(L):
    return dict(x.split("=", 1) for x in L or [])


# ---------------------------------------------------------------- set-up
def cmd_new(a):
    d = Path(a.project)
    d.mkdir(parents=True, exist_ok=True)
    if (d / "project.json").exists():
        stop("project.json exists already; edit it")
    R = {}
    for name, f in pairs(a.rec).items():
        v = json.loads(run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", f]).stdout)["streams"][0]
        w, h = v["width"], v["height"]
        if any(abs(int(q.get("rotation", 0))) in (90, 270) for q in v.get("side_data_list", [])):
            w, h = h, w
        if w >= h:
            stop(f"{f} is horizontal. Vertical stories need footage from a vertical camera.")
        n, d_ = map(int, v["avg_frame_rate"].split("/"))
        if not 29 < n / d_ < 31:
            stop(f"{f} has {n / d_:.1f} pictures per second. The cuts need 30: make a 30 fps copy with ffmpeg first (keep the sound).")
        R[name] = dict(file=f, size=[w, h], delay=[[0, 0]], views=[dict(rotation=0, wide=[w // 2, round(h * .48), round(w * .9)],
                       crease=[w // 2, round(h * .64), round(h * .22)], far=[round(h * .2), round(h * .35)])])
    dump(d / "project.json", dict(recordings=R, balls=None, strip=None, rife=None, saturation=1.2,
                                  models=dict(person="models/yolox_s.onnx", reid="models/person_reid_youtu_2021nov.onnx")))
    say("wrote", d / "project.json", "- next: view, then sync")


def cmd_view(a):
    P = Project(a.project)
    W, H = P.size(a.rec)
    v = P.view(a.rec, a.time)
    im = next(frames(P, a.rec, a.time, a.time + .2))[1]
    z = 1080 / W
    q = cv2.warpAffine(im, matrix(P, a.rec, a.time, W / 2, H / 2, W, 1080, round(H * z)), (1080, round(H * z)), flags=cv2.INTER_AREA)
    for k in range(0, H, 200):
        cv2.line(q, (0, round(k * z)), (1080, round(k * z)), (90, 90, 90), 1)
        label(q, str(k), .45, (2, round(k * z) + 14))
    for k in range(0, W, 200):
        cv2.line(q, (round(k * z), 0), (round(k * z), q.shape[0]), (90, 90, 90), 1)
        label(q, str(k), .45, (round(k * z) + 2, 34))
    box = lambda x0, y0, x1, y1, c: cv2.rectangle(q, (round(x0 * z), round(y0 * z)), (round(x1 * z), round(y1 * z)), c, 3)
    x, y, w = v["wide"]
    box(x - w / 2, y - w * OH / OW / 2, x + w / 2, y + w * OH / OW / 2, (0, 255, 0))
    x, y, h = v["crease"]
    box(x - h * .35, y - h, x + h * .35, y, (0, 0, 255))
    yy = [to_level(P, a.rec, a.time, X, Y)[1] for Y in v["far"] for X in (0, W)]
    for i in (0, 2):
        cv2.line(q, (0, round(float(yy[i]) * z)), (1080, round(float(yy[i + 1]) * z)), (255, 160, 0), 3)
    save(P.out("work", f"view-{a.rec}-{a.time:.0f}.jpg"), q)
    say(f"  green = widest shot (margin {margin(P, a.rec, a.time, *v['wide']):.0f} px, must be above 2), red = batter, blue = far end search band. Edit \"views\" until all fit.")


def cmd_sync(a):
    P = Project(a.project)
    if "=" in a.times[0]:
        pt = [(float(c), float(s) - float(c)) for s, c in (x.split("=") for x in a.times)]
        t, d = np.array(pt).T
        k = np.polyfit(t, d, 1) if np.ptp(t) > 600 else [0, float(d.mean())]
        end = float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", P.file(a.rec)], text=True).stdout)
        P.c["recordings"][a.rec]["delay"] = [[0, round(float(k[1]), 4)], [round(end), round(float(k[0] * end + k[1]), 4)]]
        dump(P.dir / "project.json", P.c)
        say("  delay now", P.c["recordings"][a.rec]["delay"], "left over (s):", np.round(d - np.polyval(k, t), 3).tolist())
        return
    T = []
    for t in map(float, a.times):
        c, loud = crack(P, a.rec, t - P.delay(a.rec, t), 1.)
        x, y, h = P.view(a.rec, t)["crease"]
        for u, im in frames(P, a.rec, c - .40, c + .06):
            T.append(label(crop_level(P, a.rec, t, im, x, y - h * .4, h * 1.5, 360, 360), f"crack {c:.3f}", .5))
            label(T[-1], f"{u:.3f}", .7, (6, 350))
    save(P.out("work", f"sync-{a.rec}.jpg"), tile(T, 7))
    say("  Read the picture time (bottom number) where bat and ball meet, then: sync", a.rec, "CRACK=PICTURE ... (hits far apart in time)")


# ---------------------------------------------------------------- find
def cmd_find(a):
    P = Project(a.project)
    C = []
    if a.time:
        for x in a.time:
            r, t = x.split("@")
            C.append(dict(id=f"{r}_{float(t):.0f}", kind=a.kind or "bat", rec=r, time=float(t), what="", match=a.match or "all", win=1.))
    elif P.c.get("balls"):
        me = a.player.lower().strip()
        for b in P.balls():
            if b["recording"] not in P.c["recordings"] or (a.match and b["match"] != a.match):
                continue
            q = dict(id=f"M{b['match']}{'ab'[int(b.get('innings') or 1) - 1]}_{b['ball']}", rec=b["recording"], time=b["time"], match=b["match"], win=a.window)
            if b["batter"].lower().strip() == me and b["runs"] >= a.runs and a.kind != "catch":
                C.append({**q, "kind": "bat", "runs": b["runs"], "what": f"{b['runs']} off {b['bowler']}"})
            if b.get("fielder", "").lower().strip() == me and "caught" in b.get("out", "").lower() and a.kind != "bat":
                C.append({**q, "kind": "catch", "what": f"{b['batter']} caught, bowler {b['bowler']}"})
        seen = {}
        for c in C:                                              # a no-ball repeats the ball number
            seen[c["id"]] = seen.get(c["id"], 0) + 1
            c["id"] += "" if seen[c["id"]] == 1 else f"x{seen[c['id']]}"
    else:
        stop("no ball list in project.json: give --time REC@SECONDS for each ball, or run `cracks REC` to list all hits")
    if not C:
        stop("nothing found; is the name written as in the ball list?")
    C = C[:getattr(a, "most", None)]
    say(f"{len(C)} candidates")
    for k in range(0, len(C), 6):
        T = []
        for c in C[k:k + 6]:
            snd, loud = crack(P, c["rec"], c["time"], c.pop("win"))
            c["crack"], c["loud"] = round(snd, 4), round(loud, 1)
            c["contact"] = round(snd - P.delay(c["rec"], snd), 4)
            r, t = c["rec"], c["contact"]
            x, y, h = P.view(r, t)["crease"]
            F = dict(frames(P, r, t - .42, t + .75, scale=.5))
            for dt in (-.4, -.1, -.033, 0, .033, .1, .7):
                im = F[min(F, key=lambda u: abs(u - t - dt))]
                M = matrix(P, r, t, x, y - h * .5, h * 1.7, 340, 340)
                M[:, :2] *= 2                                      # half-size frames
                T.append(label(label(cv2.warpAffine(im, M, (340, 340)), f"{c['id']} {c['what'][:22]}", .5), f"{dt:+.2f}", .6, (6, 332)))
            say(f"  {c['id']:10} {c['kind']:5} {c['what']:34} hit {t:.2f} ({c['time'] - t:+.2f} from the list) loud {loud:.0f} dB")
        save(P.out("work", slug(a.player), f"find-{C[k]['id']}.jpg"), tile(T, 7))
    old = load(cand_file(P, a.player), [])
    ids = {c["id"]: c for c in C}
    for c in old:                                                # the same moment again: keep what identify found
        if c["id"] in ids and abs(c["contact"] - ids[c["id"]]["contact"]) < .02:
            ids[c["id"]].update({k: v for k, v in c.items() if k not in ids[c["id"]]})
    dump(cand_file(P, a.player), [c for c in old if c["id"] not in ids] + C)
    say("  Look: bat and ball must meet in the +0.00 column, and the batter must be the right man. Wrong moment: find --time, or edit candidates.json.")


def cmd_cracks(a):
    """No ball list: every bat-like click of a recording, with the batter, to pick from."""
    from scipy.signal import butter, sosfilt
    from identify import batter
    P = Project(a.project)
    sos, L = butter(3, [1500, 7000], "band", fs=SR, output="sos"), []
    for t0 in np.arange(a.start, a.end, 300.):
        y = sosfilt(sos, sound(P, a.rec, t0, min(300., a.end - t0)).mean(1))
        e = 20 * np.log10(np.sqrt((y[:len(y) // 480 * 480].reshape(-1, 480) ** 2).mean(1)) + 1e-9)
        rise = e - np.array([np.median(e[max(0, i - 50):i + 1]) for i in range(len(e))])
        for i in np.argsort(-rise):
            if rise[i] < 18:
                break
            if all(abs(t0 + i / 100 - u) > 4 for u, _ in L):
                L.append((t0 + i / 100, rise[i]))
    L.sort()
    say(f"{len(L)} clicks; sheets of 30")
    eyes, T = Eyes(P), []
    for n, (t, q) in enumerate(L):
        b = batter(P, eyes, a.rec, t - P.delay(a.rec, t))
        im = np.zeros((260, 200, 3), np.uint8)
        if b:
            x, y, w, h = [int(max(0, v)) for v in b[1][:4]]
            im = cv2.resize(b[0][y:y + h, x:x + w], (200, 260), interpolation=cv2.INTER_AREA)
        T.append(label(im, f"{t:.1f}", .6))
        if len(T) == 30 or n == len(L) - 1:
            save(P.out("work", f"cracks-{a.rec}-{n // 30 + 1}.jpg"), tile(T, 10))
            T = []
    say(f"  Pick the player's hits, then: find PLAYER --time {a.rec}@SECONDS ...")


# ---------------------------------------------------------------- who
def cmd_profile(a):
    from identify import batter
    P = Project(a.project)
    eyes, refs, pics = Eyes(P), [], []
    C = {c["id"]: c for c in load(cand_file(P, a.player), [])}
    stem = profile_file(P, a.player, a.match)[:-5]
    for i in (a.from_ or "").split(","):
        if i and i not in C:
            stop(f"{i} is not a candidate")
        for back in (.35, .1) if i else ():
            b = batter(P, eyes, C[i]["rec"], C[i]["contact"], back)
            if b:
                pics.append((b[0], b[1]))
    for f in a.pictures or []:
        im = cv2.imread(f)
        B = eyes.people(im)
        pics.append((im, B[int((B[:, 2] * B[:, 3]).argmax())] if len(B) else [0, 0, im.shape[1], im.shape[0], 1]))
    T = []
    for im, b in pics:
        q = eyes.look(im, b)
        x, y, w, h = [int(max(0, v)) for v in b[:4]]
        T.append(cv2.resize(im[y:y + h, x:x + w], (300, 360), interpolation=cv2.INTER_AREA))
        refs.append(dict(colour=np.round(q["colour"], 1).tolist(), embed=None if q["embed"] is None else np.round(q["embed"], 4).tolist()))
    if not refs:
        stop("no person found for the profile")
    save(stem + ".jpg", tile(T, min(6, len(T))))
    cv2.imwrite(stem + "-ref.jpg", T[0])
    dump(stem + ".json", dict(name=a.player, match=a.match, outfit=a.outfit or "", refs=refs, picture=os.path.relpath(stem + "-ref.jpg", P.dir)))
    say("  Look: every picture must show the same, right person. Then: identify")


def cmd_identify(a):
    from concurrent.futures import ThreadPoolExecutor
    P = Project(a.project)
    f, choose = cand_file(P, a.player), pairs(a.choose)
    C = load(f) or stop("run find first")
    only = set(a.only.split(",")) if a.only else set(choose) or {c["id"] for c in C}
    todo = [c for c in C if c["id"] in only]
    eyes = Eyes(P)
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(lambda c: (where_batter if c["kind"] == "bat" else where_catcher)(P, eyes, c, a, choose), todo))
    dump(f, C)
    say("  Look at every sheet. Wrong person: identify --choose ID=NUMBER, or points + type \"him\" in candidates.json. Read net / catch times there too.")


def refs_of(P, a, c):
    prof = load(profile_file(P, a.player, a.match or c["match"]), {"refs": []})
    return [dict(colour=q["colour"], embed=q["embed"] and np.array(q["embed"])) for q in prof["refs"]]


def where_batter(P, eyes, c, a, choose):
    from ball import blobs, net, path
    from identify import batter
    r, tc, refs = c["rec"], c["contact"], refs_of(P, a, c)
    flight, _ = path(blobs(P, r, tc + .1, tc + 2.))
    n = net(flight, tc)
    b = batter(P, eyes, r, tc)
    x, y, h = P.view(r, tc)["crease"]
    w, bx = h * 2.6, None
    im = next(frames(P, r, tc + .9, tc + .96))[1]                 # where he is when the push-in ends
    B = eyes.people(crop_level(P, r, tc, im, x, y - h * .3, w, 832, 832))
    B = B[B[:, 3] > .35 * 832 / 2.6]
    if len(B):
        k = B[np.argmin(np.hypot(B[:, 0] + B[:, 2] / 2 - 416, B[:, 1] + B[:, 3] - 512))]
        bx = round(x - w / 2 + float(k[0] + k[2] / 2) * w / 832)
    c.update(net_found=n and round(n, 2), likeness=round(alike(eyes.look(*b), refs), 2) if b and refs else None, batter_x=bx)
    c["flight"] = [[round(float(t - tc), 3), round(float(x)), round(float(y))] for t, x, y in flight]
    if not (getattr(a, "quick", False) and n):                     # slow to draw, and only needed to read the time by eye
        ball_sheet(P, c, flight, a.player)
    say(f"  {c['id']:10} bat   likeness {c['likeness']}  net {c['net_found'] or 'NOT FOUND, read it on the sheet'}  batter x {bx}")


def where_catcher(P, eyes, c, a, choose):
    from ball import blobs, path
    from identify import confidence, follow, scan_far
    r, tc, refs = c["rec"], c["contact"], refs_of(P, a, c)
    if not refs:
        stop(f"no profile for match {c['match']}: run profile first (a catch needs to know what he wears)")
    flight, _ = path(blobs(P, r, tc + .1, tc + 2.8))
    c["flight"] = [[round(float(t - tc), 3), round(float(x)), round(float(y))] for t, x, y in flight]
    if a.film and c["id"] not in choose:                                                  # mode ai: no search, somebody reads the place from a film sheet
        c["asked"] = True
        return film_sheet(P, c, flight, a)
    clothes = zlib.crc32(str([q["colour"] for q in refs]).encode())       # another profile needs another scan
    cache = P.out("work", slug(a.player), f"scan-{c['id']}-{clothes:08x}.npz")
    if os.path.exists(cache):
        R = list(np.load(cache, allow_pickle=True)["R"])
    else:
        R = scan_far(P, eyes, r, tc - .7, tc + 3.4, refs)
        q = np.empty(len(R), object)
        q[:] = R
        np.savez_compressed(cache, R=q)
    uniq = []
    for t in follow(P, r, R, refs, flight):                          # one entry per person
        if all(np.hypot(*(t["path"][:, 1:3].mean(0) - u["path"][:, 1:3].mean(0))) > .3 * np.median(u["path"][:, 4]) for u in uniq):
            uniq.append(t)
    uniq, n = uniq[:10], int(choose.get(c["id"], 1))
    if not 1 <= n <= len(uniq):
        stop(f"{c['id']}: choose a number from 1 to {len(uniq)}")
    conf, why = confidence(uniq, flight)
    him = uniq[n - 1]
    c.update(confidence=conf, why=why, chosen=n, look=round(him["look"], 2), him=keys(him["path"], tc),
             catch_found=round(him["at"] - tc, 2) if him["at"] and him["ball"] > .4 else None)
    if c["id"] in choose:
        c.update(confidence=1., why=["chosen by eye"])
    catch_sheet(P, c, uniq, flight, a.player)
    say(f"  {c['id']:10} catch confidence {c['confidence']} {'; '.join(why)}  catch {c['catch_found'] or 'time NOT FOUND, read it on the sheet'}")


def keys(q, tc):
    """Person path -> [[seconds after contact, x, y], ...] lightly smoothed."""
    from scipy.ndimage import median_filter
    x, y = [median_filter(q[:, k], 3, mode="nearest") for k in (1, 2)]
    K = [[round(float(t - tc), 3), round(float(u)), round(float(v))] for t, u, v in zip(q[:, 0], x, y)]
    return [[-3, *K[0][1:]]] + K + [[9, *K[-1][1:]]]


def ball_sheet(P, c, flight, player):
    """All small moving spots, coloured by time after the hit: the ball draws a line, and the net is where the line bends or stops."""
    r, tc, (W, H) = c["rec"], c["contact"], P.size(c["rec"])
    y1 = float(to_level(P, r, tc, W / 2, P.view(r, tc)["far"][1])[1])
    F = list(frames(P, r, tc + .1, tc + 2., crop=(0, 0, W, int(P.view(r, tc)["far"][1]) // 2 * 2)))
    ow, oh = 1600, round(1600 * y1 / W)
    z, M = ow / W, matrix(P, r, tc, W / 2, y1 / 2, W, ow, oh)
    G = [cv2.warpAffine(im, M, (ow, oh), flags=cv2.INTER_AREA) for _, im in F]
    bg = np.median(np.stack(G[::5]), 0).astype(np.uint8)
    out = bg // 3
    hue = lambda dt: cv2.cvtColor(np.uint8([[[int(165 * (1 - min(dt / 2, 1))), 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
    for k, (t, _) in enumerate(F):
        q = np.minimum(cv2.absdiff(G[k], G[max(k - 1, 0)]).max(2), cv2.absdiff(G[k], G[min(k + 1, len(G) - 1)]).max(2))
        q = np.minimum(q, cv2.absdiff(G[k], bg).max(2))
        _, lab, st, _ = cv2.connectedComponentsWithStats((q > 18).astype(np.uint8), connectivity=8)
        keep = (st[:, 4] >= 3) & (st[:, 4] <= 200) & (st[:, 2:4].max(1) < 34)
        keep[0] = False
        out[keep[lab]] = hue(t - tc)
    for k in range(1, 20):
        label(out, f"{k / 10:.1f}", .7, (20 + 60 * k, 30), hue(k / 10))
    for t, x, y in flight[::3]:
        label(out, f"{t - tc:.2f}", .4, (round(x * z) + 10, round(y * z)), (255, 255, 255))
    label(out, f"{c['id']} {c['what']}   net proposed: {c['net_found']}", .8, (20, 64), (255, 255, 255))
    save(P.out("work", slug(player), f"ball-{c['id']}.jpg"), out)


def film_sheet(P, c, flight, a):
    """Twelve moments after the hit with a grid and the followed ball: enough to read the catcher's place and the time by eye."""
    r, tc, (W, _) = c["rec"], c["contact"], P.size(c["rec"])
    y0, y1 = P.view(r, tc)["far"]
    F = list(frames(P, r, tc + .3, tc + 2.6))
    end = flight[-1, 0] - tc if len(flight) else None
    if end:                                                        # near the end of the ball path
        x, y, w, cols, U = *flight[-1, 1:], 760, 4, np.linspace(end - .45, end + 1.2, 12)
    else:
        x, y, w, cols, U = W / 2, (y0 + y1) / 2, W, 2, np.linspace(.4, 2.05, 12)
    ow = 1920 // cols
    h = w * .75 if end else y1 - y0
    oh, z, T = round(h * ow / w), ow / w, []
    for u in U:
        t, im = min(F, key=lambda f: abs(f[0] - tc - u))
        q = crop_level(P, r, tc, im, x, y, w, ow, oh)
        for g in range(int((x - w / 2) // 100 + 1) * 100, int(x + w / 2), 100):
            cv2.line(q, (round((g - x + w / 2) * z), 0), (round((g - x + w / 2) * z), oh), (150, 150, 150), 1)
            label(q, str(g), .4, (round((g - x + w / 2) * z) + 2, oh - 5))
        for g in range(int((y - h / 2) // 100 + 1) * 100, int(y + h / 2), 100):
            cv2.line(q, (0, round((g - y + h / 2) * z)), (ow, round((g - y + h / 2) * z)), (150, 150, 150), 1)
            label(q, str(g), .4, (2, round((g - y + h / 2) * z) - 3))
        for v, bx, by in flight:
            if abs(v - t) < .02:
                cv2.circle(q, (round((bx - x + w / 2) * z), round((by - y + h / 2) * z)), 12, (0, 255, 255), 1)
        T.append(label(q, f"{t - tc:.2f}", .8, (ow // 2 - 30, 24)))
    f = P.out("work", slug(a.player), f"film-{c['id']}.jpg")
    save(f, tile(T, cols), 88)
    say(f"  {c['id']:10} catch {c['what']}: read the catcher on the film sheet")


def catch_sheet(P, c, tracks, flight, player):
    """Top: numbered possible people at the moment the ball ends. Below: the chosen one enlarged, or film strips of the best six."""
    r, tc, t0 = c["rec"], c["contact"], c["contact"] + (c["catch_found"] or .9)
    W, _ = P.size(r)
    F = list(frames(P, r, tc + .1, tc + 2.45))
    im = F[int(np.argmin([abs(t - t0) for t, _ in F]))][1]
    at = lambda q, t: [np.interp(t, q[:, 0], q[:, k]) for k in (1, 2, 4)]
    y = at(tracks[0]["path"], t0)[1]
    top = crop_level(P, r, tc, im, W / 2, y - 60, W, 1920, 620)
    z = 1920 / W
    for n, k in enumerate(tracks, 1):
        x_, y_, h_ = at(k["path"], t0)
        X, Y = round(x_ * z), round((y_ - y + 60) * z + 310)
        cv2.putText(top, str(n), (X - 10, Y - round(h_ * z * .62)), 0, 1.1, (0, 0, 0), 6)
        cv2.putText(top, str(n), (X - 10, Y - round(h_ * z * .62)), 0, 1.1, (0, 255, 255), 2)
        label(top, f"{n}: score {k['score']:.2f} look {k['look']:.2f} ball {k['ball']:.2f} moved {k['moved']:.1f}", .6, (20, 30 + 26 * n))
    for t, x_, y_ in flight:
        cv2.circle(top, (round(x_ * z), round((y_ - y + 60) * z + 310)), 3, (0, 255, 255), -1)
    label(top, f"{c['id']} {c['what']}  confidence {c['confidence']}  chosen {c['chosen']}", .7, (20, 26))
    T = []
    if c["confidence"] > .5:                                       # the chosen one, large, on every 2nd frame
        q = np.array(c["him"], float)
        for k, (t, im) in enumerate(F):
            if k % 2 == 0:
                x_, y_ = np.interp(t - tc, q[:, 0], q[:, 1]), np.interp(t - tc, q[:, 0], q[:, 2])
                T.append(label(crop_level(P, r, tc, im, x_, y_ - 40, 300, 240, 260), f"{t - tc:.2f}", .5, (4, 18)))
        rows = tile(T, 8)
    else:                                                          # not sure: one film strip for each of the six best
        for n, p in enumerate(tracks[:6], 1):
            q = p["path"]
            for u in np.arange(.4, 2.1, .15):
                t, im = min(F, key=lambda f: abs(f[0] - tc - u))
                x_, y_ = np.interp(t, q[:, 0], q[:, 1]), np.interp(t, q[:, 0], q[:, 2])
                T.append(label(crop_level(P, r, tc, im, x_, y_ - 30, 230, 160, 200), f"{n}: {t - tc:.2f}", .5, (4, 18)))
        rows = tile(T, 12)
    save(P.out("work", slug(player), f"catch-{c['id']}.jpg"), np.vstack([top, rows]))


def cmd_points(a):
    P = Project(a.project)
    W, H = P.size(a.rec)
    x, y = map(float, a.at.split(",")) if a.at else (W / 2, float(np.mean(P.view(a.rec, a.start)["far"])))
    T = []
    for k, (t, im) in enumerate(frames(P, a.rec, a.start, a.end)):
        if k % a.every:
            continue
        q = crop_level(P, a.rec, t, im, x, y, a.w, 640, 640)
        for g in range(int((x - a.w / 2) // 50 + 1) * 50, int(x + a.w / 2), 50):
            u = round((g - x + a.w / 2) * 640 / a.w)
            cv2.line(q, (u, 0), (u, 640), (200, 200, 200) if g % 100 == 0 else (110, 110, 110), 1)
            if g % 100 == 0:
                label(q, str(g), .45, (u + 2, 636))
        for g in range(int((y - a.w / 2) // 50 + 1) * 50, int(y + a.w / 2), 50):
            u = round((g - y + a.w / 2) * 640 / a.w)
            cv2.line(q, (0, u), (640, u), (200, 200, 200) if g % 100 == 0 else (110, 110, 110), 1)
            if g % 100 == 0:
                label(q, str(g), .45, (2, u - 2))
        T.append(label(q, f"{t - (a.hit or 0):.3f}", .8, (240, 26)))
    for i in range(0, len(T), 9):
        save(P.out("work", f"points-{a.rec}-{a.start:.1f}-{i // 9 + 1}.jpg"), tile(T[i:i + 9], 3), 80)
    say("  Read the middle of his body as [seconds after the hit, x, y] and type the list as \"him\" in candidates.json or story.json (give --hit to see times after the hit).")


# ---------------------------------------------------------------- plan
def still(P, c, wide, him, end):
    """One fixed window for a catch: the batter at the crease and every place of the catcher, never enlarged past the recording's own pixels."""
    x, y, h = P.view(c["rec"], c["contact"])["crease"]
    t = np.arange(-.2, end, .05)
    X, Y = [np.interp(t, [k[0] for k in him], [k[j] for k in him]) for j in (1, 2)]
    x0, x1 = min(x - .45 * h, X.min() - .2 * h), max(x + .45 * h, X.max() + .2 * h)
    y0, y1 = min(y - 1.15 * h, Y.min() - .35 * h), max(y + .1 * h, Y.max() + .2 * h)
    w = float(np.clip(max(x1 - x0, (y1 - y0) * OW / OH), min(OW, wide[2]), wide[2]))
    return [round((x0 + x1) / 2), round((y0 + y1) / 2), round(w)]


def cmd_plan(a):
    P = Project(a.project)
    C = {c["id"]: c for c in load(cand_file(P, a.player), [])}
    nets, catches, S = pairs(a.net), pairs(a.catch), []
    use = a.use.split(",")
    if len(set(use)) != len(use):
        stop("a ball is used twice")
    for i in use:
        c = C.get(i) or stop(f"{i} is not a candidate")
        wide = P.view(c["rec"], c["contact"])["wide"]
        prof = load(profile_file(P, a.player, a.match or c["match"]), {})
        s = {k: c[k] for k in ("id", "kind", "rec", "contact", "crack", "what")} | dict(ref=prof.get("picture"))
        last = i == use[-1]
        if c["kind"] == "bat":
            net = float(nets.get(i) or c.get("net_found") or stop(f"{i}: when does the ball meet the net? Give --net {i}=SECONDS"))
            s |= dict(net=net, pre=.7 if i == use[0] else .5, post=round(net + (.8 if last else .4), 2))
            if a.zoom:
                w = round(wide[2] / 1.325)
                x = c.get("batter_x") or wide[0]
                while margin(P, c["rec"], c["contact"], x, wide[1] - 290, w) < 8 and abs(x - wide[0]) > 4:
                    x += 4 if x < wide[0] else -4
                s |= dict(push=[0, 1.0], to=[round(x), wide[1] - 290, w])
            else:
                s |= dict(still=wide)
        else:
            if "him" not in c:
                stop(f"{i}: run identify first")
            k = float(catches.get(i) or c.get("catch_found") or stop(f"{i}: when is the catch? Give --catch {i}=SECONDS"))
            s |= dict(catch=k, pre=.6, end=round(k + 1.5, 2), slow=[round(k - .33, 2), round(k + .2, 2)], him=c["him"])
            if a.zoom:
                s |= dict(zoom=[round(min(-.2, max(.3, k - .32) - .8), 2), round(max(.3, k - .32), 2)], w=round(wide[2] / 5.9),
                          lead=[[0, 0]], lift=[[0, -45], [k - .2, -45], [k + .3, -15]])
            else:
                s |= dict(still=still(P, c, wide, c["him"], k + 1.5))
        S.append(s | {"from": wide})
    f = P.out("stories", a.story, "story.json")
    if os.path.exists(f) and not a.replace:
        stop(f"{f} exists; use --replace or edit it")
    dump(f, dict(player=a.player, shots=S))
    n = sum(s["pre"] + s["post"] if s["kind"] == "bat" else s["pre"] + s["end"] + s["slow"][1] - s["slow"][0] for s in S)
    say(f"  {f}: {len(S)} shots, about {n:.1f} s. Every value may be edited by hand; then render, finish, check.")


def story(a):
    P = Project(a.project)
    d = str(P.dir / "stories" / a.story)
    S = load(d + "/story.json")
    return P, d, (S or stop("no such story: run plan"))["shots"]


def cmd_render(a):
    from concurrent.futures import ThreadPoolExecutor
    from render import shot
    P, d, S = story(a)
    os.makedirs(d + "/seg", exist_ok=True)
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(lambda s: shot(P, s, f"{d}/seg/{s['id']}"), [s for s in S if not a.ids or s["id"] in a.ids.split(",")]))


def rendered(a):
    P, d, S = story(a)
    old = [s["id"] for s in S if (load(f"{d}/seg/{s['id']}.json") or {}).get("shot") != s]
    if old:
        stop(f"not rendered since the last change: clips.py -p {a.project} render {a.story} {','.join(old)}")
    return P, d, S


def cmd_finish(a):
    from finish import finish
    P, d, S = rendered(a)
    finish(P, d, a.story, S, a.draft)


def cmd_check(a):
    from check import check
    P, d, S = rendered(a)
    raise SystemExit(0 if check(P, d, a.story, S) else 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-p", "--project", required=True)
    q = p.add_subparsers(dest="cmd", required=True)

    def add(name, *args):
        s = q.add_parser(name)
        for n, k in args:
            s.add_argument(*n.split("|"), **k)

    opt = {}
    many = dict(nargs="+")
    add("new", ("--rec", dict(action="append", required=True)))
    add("view", ("rec", opt), ("time", dict(type=float)))
    add("sync", ("rec", opt), ("times", many))
    add("find", ("player", opt), ("--match", opt), ("--kind", dict(choices=["bat", "catch"])), ("--time", many), ("--runs", dict(type=int, default=4)),
        ("--window", dict(type=float, default=1.6)))
    add("cracks", ("rec", opt), ("start", dict(type=float)), ("end", dict(type=float)))
    add("profile", ("player", opt), ("--match", dict(required=True)), ("--from", dict(dest="from_")), ("--pictures", many), ("--outfit", opt))
    add("identify", ("player", opt), ("--match", opt), ("--only", opt), ("--choose", many), ("--film", dict(action="store_true")))
    add("points", ("rec", opt), ("start", dict(type=float)), ("end", dict(type=float)), ("--at", opt), ("--w", dict(type=float, default=500)),
        ("--every", dict(type=int, default=4)), ("--hit", dict(type=float)))
    add("plan", ("story", opt), ("player", opt), ("--use", dict(required=True)), ("--match", opt), ("--net", many), ("--catch", many),
        ("--zoom", dict(action="store_true")), ("--replace", dict(action="store_true")))
    add("render", ("story", opt), ("ids", dict(nargs="?")))
    add("finish", ("story", opt), ("--draft", dict(action="store_true")))
    add("check", ("story", opt))
    add("auto", ("player", opt), ("--match", opt), ("--kind", dict(choices=["bat", "catch"])), ("--mode", dict(choices=["compute", "ai"], default="compute")),
        ("--seconds", dict(type=float, default=14)), ("--runs", dict(type=int, default=4)), ("--time", many), ("--story", opt), ("--mix", dict(action="store_true")),
        ("--choose", many), ("--him", many), ("--catch", many), ("--net", many), ("--skip", opt), ("--zoom", dict(action="store_true")), ("--draft", dict(action="store_true")), ("--replace", dict(action="store_true")))
    a = p.parse_args()
    if a.cmd == "auto":
        from auto import cmd_auto
        return cmd_auto(a)
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
