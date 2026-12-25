"""Join an official ball-by-ball CSV with ball times -> balls.csv for project.json.

  python import_balls.py ball-by-ball.csv OUT.csv A=times_a.csv [B=times_b.csv ..]

ball-by-ball.csv: no, inning, over_ball, bowler, batter, runs_bat, is_out, out_how, commentary ("..., Caught by NAME").
times_x.csv (one per recording): time_in_video_s, match, innings, over_ball, bowler, batter."""
import csv, re, sys
from collections import defaultdict


def rows(f):
    with open(f, encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


clean = lambda n: " ".join(n.split())
src, out, *times = sys.argv[1:]
balls = defaultdict(list)
for b in rows(src):
    f = re.search(r"Caught (?:by|Behind by) ([^\n,]+)", b["commentary"])
    balls[b["no"], b["inning"]].append(dict(match=b["no"], innings=b["inning"], ball=b["over_ball"], batter=clean(b["batter"]), bowler=clean(b["bowler"]),
                                            fielder=clean(f[1]) if f else "", runs=b["runs_bat"], out=b["out_how"] if b["is_out"] == "1" else ""))
done, lost = [], 0
for x in times:
    rec, f = x.split("=", 1)
    at = defaultdict(int)
    for t in rows(f):                                                  # both lists are in playing order
        k = t["match"], t["innings"]
        want = t["over_ball"], clean(t["batter"]), clean(t["bowler"])
        j = next((j for j in range(at[k], len(balls[k])) if (balls[k][j]["ball"], balls[k][j]["batter"], balls[k][j]["bowler"]) == want), None)
        if j is None:
            lost += 1
            continue
        at[k] = j + 1
        done.append(dict(recording=rec, time=t["time_in_video_s"]) | balls[k][j])
with open(out, "w", encoding="utf-8", newline="") as h:
    w = csv.DictWriter(h, done[0].keys())
    w.writeheader()
    w.writerows(done)
print(f"{len(done)} balls written, {lost} times without a matching ball")
