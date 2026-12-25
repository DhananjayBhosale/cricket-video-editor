"""The whole way with one command. Every decision comes from measurements; a ball that is not sure is left out (mode compute)
or put to the AI or the user as one short question (mode ai)."""
from argparse import Namespace as N
from collections import Counter
from clips import *

NET = {6: .95, 4: 1.0}                                                # usual time to the net when the ball was not followed


def sure(c):
    """None when the measurements are good enough, else the question that is left."""
    if c["kind"] == "bat":
        return None if (c.get("likeness") or 0) >= .5 else "is this the right batter?"
    if "him" not in c or c["confidence"] <= .5:
        return "who catches the ball, and when?"
    return None if c.get("catch_found") else "when is the ball in his hands?"


def length(c, nets, catches):
    if c["kind"] == "bat":
        return .9 + net_time(c, nets)
    return 2.63 + float(catches.get(c["id"]) or c["catch_found"])


def net_time(c, nets):
    return float(nets.get(c["id"]) or c.get("net_found") or NET.get(c.get("runs"), .95))


def prepare(a, kinds):
    """Candidates with contact, profile and person for every ball of this player."""
    base = dict(project=a.project, player=a.player, match=a.match, time=a.time, window=1.6)
    P = Project(a.project)
    answers = {**pairs(a.him), **pairs(a.choose), **pairs(a.catch), **pairs(a.net)}
    if not answers or not set(answers) <= {c["id"] for c in load(cand_file(P, a.player), [])}:      # answers belong to balls found before
        for k in kinds:
            try:
                cmd_find(N(**base, kind=k, runs=a.runs))
            except SystemExit as e:
                say(f"  {k}: {e}")
    C = load(cand_file(P, a.player), [])
    C = [c for c in C if c["kind"] in kinds and (not a.match or c["match"] == a.match)]
    if not C:
        stop("nothing to work with")
    for m in sorted({c["match"] for c in C}):
        if os.path.exists(profile_file(P, a.player, m)):
            continue
        mine = sorted((c for c in C if c["match"] == m and c["kind"] == "bat"), key=lambda c: -c.get("runs", 6))[:3]
        if not mine and P.c.get("balls"):                               # he only catches here: learn his clothes from any ball he faced
            cmd_find(N(**{**base, "match": m, "time": None}, kind="bat", runs=0, most=3))
            mine = [c for c in load(cand_file(P, a.player), []) if c["match"] == m and c["kind"] == "bat"][:3]
        if not mine:
            say(f"  match {m}: he never bats here, so his clothes are unknown. Give pictures: profile \"{a.player}\" --match {m} --pictures ..")
            continue
        cmd_profile(N(project=a.project, player=a.player, match=m, from_=",".join(c["id"] for c in mine), pictures=None, outfit=None))
    have = {c["match"] for c in C if os.path.exists(profile_file(P, a.player, c["match"]))}
    choose = pairs(a.choose)
    C = load(cand_file(P, a.player))
    asked_for = {f"{r}_{float(t):.0f}" for r, t in (x.split("@") for x in a.time or [])}
    mine = lambda c: (c["match"] in have and c["kind"] in kinds and (not a.match or c["match"] == a.match)
                      and c.get("runs", 6) >= a.runs and (not asked_for or c["id"] in asked_for))
    todo = [c["id"] for c in C if mine(c) and (c["id"] in choose or ("likeness" not in c and "confidence" not in c and not (c.get("asked") and a.mode == "ai")))]
    if todo:
        cmd_identify(N(project=a.project, player=a.player, match=None, only=",".join(todo), choose=a.choose, film=a.mode == "ai", quick=True))
    return P, [c for c in load(cand_file(P, a.player)) if mine(c)]


def review(P, d, story):
    """One page with everything that eyes must check."""
    T = [cv2.imread(f"{d}/sheets/proof.jpg")]
    if P.c.get("strip"):
        T.append(cv2.imread(f"{d}/sheets/strips.jpg"))
    T = [cv2.resize(t, (1600, round(t.shape[0] * 1600 / t.shape[1])), interpolation=cv2.INTER_AREA) for t in T]
    save(f"{d}/sheets/review.jpg", np.vstack(T), 88)


def cmd_auto(a):
    from time import time
    t0, nets, catches = time(), pairs(a.net), pairs(a.catch)
    kinds = [a.kind] if a.kind else ["bat", "catch"]
    P, C = prepare(a, kinds)
    him, spent = pairs(a.him), [time() - t0]
    if him or catches:                                                           # places read by eye: ID=SECONDS:X,Y/SECONDS:X,Y
        everyone = load(cand_file(P, a.player))
        for c in [*everyone, *C]:
            if c["id"] in him:
                K = sorted([float(t), *map(float, xy.split(","))] for t, xy in (v.split(":") for v in him[c["id"]].split("/")))
                c.update(him=[[-3, *K[0][1:]], *K, [9, *K[-1][1:]]], confidence=1., why=["read by eye"])
            if c["id"] in catches:
                c["catch_found"] = float(catches[c["id"]])
        dump(cand_file(P, a.player), everyone)
    skip = set((a.skip or "").split(","))
    open_ = [(c, q) for c in C if c["id"] not in skip and (q := sure(c))]
    good = [c for c in C if c["id"] not in skip and not sure(c)]
    if open_:
        say("\nNOT SURE:" if a.mode == "ai" else "\nLEFT OUT, not sure enough:")
        for c, q in open_:
            kind = "film" if c.get("asked") and "him" not in c else "catch" if c["kind"] == "catch" else "ball"
            say(f"  {c['id']:10} {c['what']:36} {q}\n             look at {P.out('work', slug(a.player), kind + '-' + c['id'] + '.jpg')}")
        say("  Then give the same command again with the answers:")
        say("    numbered sheet:  --choose ID=NUMBER --catch ID=SECONDS       (SECONDS = first picture with the ball in his hands)")
        say("    film sheet:      --him ID=0.4:X,Y/1.0:X,Y/2.0:X,Y --catch ID=SECONDS       (middle of his body at 3 to 5 times)")
        say("    not usable:      --skip ID,ID")
        if a.mode == "ai":
            raise SystemExit(3)
    out = []
    for k in ([None] if a.mix else kinds):
        G = [c for c in good if k in (None, c["kind"])]
        rank = {c["id"]: (c.get("runs", 6), c.get("confidence", c.get("likeness") or 0), bool(c.get("net_found"))) for c in G}
        G.sort(key=lambda c: rank[c["id"]], reverse=True)
        use, total = [], .6
        for c in G:
            if total + length(c, nets, catches) <= a.seconds + .5 or not use:
                use.append(c)
                total += length(c, nets, catches)
        if not use:
            say(f"  no {'ball' if k is None else k} is sure enough for a story")
            continue
        if len(use) > 2:                                                 # best first, second best last, the others as they happened
            use = [use[0], *sorted(use[2:], key=lambda c: (c["rec"], c["contact"])), use[1]]
        name = a.story or slug(a.player) + (f"-{a.match}" if a.match else "") + {"bat": "-batting", "catch": "-catches", None: ""}[k]
        if a.story and len(kinds) > 1 and not a.mix:
            name += {"bat": "-batting", "catch": "-catches"}[k]
        base, n = name, 1
        while not a.replace and (P.dir / "stories" / name).exists():       # never overwrite a story that somebody may have approved
            n += 1
            name = f"{base}-{n}"
        ids = [c["id"] for c in use]
        guess = [c["id"] for c in use if c["kind"] == "bat" and c["id"] not in nets and not c.get("net_found")]
        cmd_plan(N(project=a.project, player=a.player, story=name, match=None, use=",".join(ids), zoom=a.zoom, replace=a.replace,
                   net=[f"{c['id']}={net_time(c, nets)}" for c in use if c["kind"] == "bat"],
                   catch=[f"{c['id']}={c['catch_found']}" for c in use if c["kind"] == "catch"]))
        q = N(project=a.project, story=name, ids=None, draft=a.draft)
        t1 = time()
        cmd_render(q)
        t2 = time()
        cmd_finish(q)
        ok = True
        if not a.draft:
            try:
                cmd_check(q)
            except SystemExit as e:
                ok = not e.code
        d = str(P.dir / "stories" / name)
        if not a.draft:
            review(P, d, name)
        spent += [t2 - t1, time() - t2]
        out.append((name, ok, ids, guess, d))
    if not out:
        stop("no story made: no ball was sure enough")
    say(f"\nREADY in {time() - t0:.0f} s, mode {a.mode} (finding {spent[0]:.0f}, rendering {sum(spent[1::2]):.0f}, joining and checking {sum(spent[2::2]):.0f})")
    for name, ok, ids, guess, d in out:
        say(f"  {name}: {'draft, not checked' if a.draft else 'measured checks passed' if ok else 'A CHECK FAILED, read above'}; balls {', '.join(ids)}"
            + (f"; time at the net estimated for {', '.join(guess)}" if guess else ""))
        say(f"    videos {d}/out/   look at this one page: {d}/sheets/review.jpg")
    if not all(o[1] for o in out):
        raise SystemExit(1)
