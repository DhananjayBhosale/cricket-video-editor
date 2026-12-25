---
name: cricket-video-editor
description: Make a short vertical cricket story (8 to 20 s) of one named player, batting or catching, from a long recording of a fixed vertical phone camera, with still frames (a zoom only on request), half-speed catches and an optional score strip. One command finds the player by clothes, shirt number, position and ball list; no face recognition. Use when the user asks for cricket clips, highlights, a reel or a story of a named player or of themselves. Do not use for horizontal video, live streams, or other sports.
argument-hint: "[player name] [match] [batting|catches] [fast|careful] [recording or project folder]"
---

# Cricket Video Editor

One tool, `scripts/clips.py`, does every step on a **project folder** with one `project.json` (recordings, camera settings, ball list,
score strip). The skill folder holds no player data: pictures, profiles and stories stay in the project folder.

Any model that can read pictures can run it, because the computer does the measuring. Keep the model the user chose.

## Rules that always hold

- Never post or upload. The result is a private file for the user.
- **No face recognition.** A person is found by clothes, shirt number, position, ball flight and ball list. Never by a face model.
- Identity is **per match**: clothes change. Make one profile for each player and match.
- **Always look at `review.jpg` before you give a video to the user.** The checks measure sound and picture; they cannot see who it is.
- Only footage from a vertical camera. Never crop a horizontal picture into a vertical one (`new` refuses it).
- No boxes, frames or arrows round people. No logo changes. No readable phone number. Neutral words about both teams.
- Do not edit the recordings. Do not overwrite a story the user approved: give the new one another name.
- Video work is heavy. If the project belongs to another computer, run it there: read `references/remote.md`.

## Start

`PY` = Python with `opencv-python numpy scipy soundfile`; `ffmpeg` and `ffprobe` on PATH.
`CC` = `PY <skill>/scripts/clips.py -p <project folder>`.

- The folder has a `project.json`: go on.
- It has none: read `references/setup.md` and do `new`, `view`, `sync` once per recording.
- The project belongs to another computer: read `references/remote.md` and run it there.

## The normal way: one command

    CC auto "PLAYER" --match M [--kind bat|catch] [--mode compute|ai] [--seconds 14]

It finds his balls, learns his clothes, finds him, cuts, renders, checks, and makes one story for batting and one for catches
(`--mix` puts both in one story). It never overwrites an older story.

### Choose the mode

| | `--mode compute` (default) | `--mode ai` |
|---|---|---|
| Who finds the catcher | the computer searches every picture | you read one picture per catch |
| Your work | look at one page at the end | answer one question per catch, then look at the page |
| Not sure | the ball is left out and named | you decide |
| Machine time, story with 2 catches and 1 six | 163 s | 110 s and your reading |
| Take it when | the user says nothing, or wants little AI use | the user wants it fast, or there are many catches |

The look, sound and checks are the same. For **batting only** both modes do the same work, so use `compute`.
Quick look first: add `--draft` (small file, no checks).

### Read the result

- **Exit 0, `READY`:** open `stories/NAME/sheets/review.jpg` and check three things:
  1. The same man as in REFERENCE in every row: clothes, shirt number, shoes.
  2. In a catch the ball goes into *his* hands.
  3. In the score strips: the runs, the over and the wicket fit the ball.
  Then open `NAME-sheet.jpg`: no readable phone number, he does not leave the picture early. All good: give the files to the user.
- **Exit 1:** nothing was sure enough, or a check failed. The lines above say what. Never deliver a story with a failed check.
- **Exit 3 (mode ai):** questions. Look at each named picture and give **the same command again plus the answers**.
- **`LEFT OUT` (mode compute):** the story is made without these balls. If the user wants them, answer them in the same way.

### Answer a question

- **`catch-ID.jpg`** (numbered people, one film strip for each): in whose hands does the ball end? Who reaches, and closes his hands?
  Do his clothes fit the profile picture? `--choose ID=NUMBER --catch ID=SECONDS`
- **`film-ID.jpg`** (12 moments, grid, ball in a yellow circle): find the man whom the ball reaches. Read the middle of his body at
  4 to 6 times from the grid numbers. `--him "ID=0.4:715,1270/1.0:675,1262/1.6:612,1285" --catch ID=1.0`
- `--catch` = the first picture with the ball in his hands. The time is written on each picture.
- He is hidden, or two men stay possible: `points` (below), or `--skip ID`. Do not guess. A missing ball is better than a wrong man.
- `time at the net estimated`: normal. To set it, read `work/PLAYER/ball-ID.jpg` (the line of the ball bends or stops at the net): `--net ID=0.95`

Example: `CC auto "PLAYER" --match 5 --kind catch --choose A=4 B=2 --catch A=0.95 B=1.4`

### Wishes after the first video

| Wish | Do |
|---|---|
| shorter or longer | `--seconds 10` |
| with a zoom | `--zoom` |
| without one ball | `--skip ID` |
| only sixes | `--kind bat --runs 6` |
| other order or time | edit `stories/NAME/story.json`, then `CC render NAME`, `CC finish NAME`, `CC check NAME` |
| no score strip | take `NAME-notext.mp4`, it is always made |

Tell the user: the files, which balls, what you decided by eye, what was left out.

## Without a ball list

- Batting: `CC cracks A START END` lists every bat-like click with a picture of the batter. Pick his, then
  `CC auto "PLAYER" --kind bat --time A@1234.5 A@2345`.
- Catches: ask the user for rough times (within 1.5 s), then the same with `--kind catch`.
- He never bats in this match: `CC profile "PLAYER" --match M --pictures a.jpg b.jpg` first, with whole-body pictures from that match.
  Only an outfit is known: find him with `points`, save one picture, use `--pictures`.

## Step by step, when `auto` is not enough

`find`, `profile --from ID,ID`, `identify [--choose ID=N]`, `plan STORY "PLAYER" --use ID,ID [--net ..] [--catch ..]`, `render STORY [ID]`,
`finish STORY`, `check STORY`. Each prints which sheet to look at. On `find-*.jpg` bat and ball must meet in the `+0.00` column.
Biggest hit first, second biggest last, no ball twice.
If the ball list says "caught by him" but the pictures show another man, do not use the ball, and tell the user.

## Points by hand

`CC points A FROM TO --at X,Y --w 500 --hit CONTACT` writes enlarged pictures with a grid in the same coordinates that the
tool uses. Read the middle of his body every 0.2 s and at each change of direction. Type `"him": [[seconds after hit, x, y], ...]`
in `story.json` (or in `work/PLAYER/candidates.json` before `plan`). First point about -3, last about 9, so that the ends are held.
A list of points moves the camera smoothly; do not add more points than needed.

## Cut rules (the approved look, already the defaults of `plan`)

| Part | Batting | Catch |
|---|---|---|
| Start | 0.5 s before the hit, first shot 0.7 s | 0.6 s before the hit |
| End | 0.4 s after the ball meets the net, last shot 0.8 s | 1.5 s of real time after the catch |
| Speed | normal | half speed for about 1 s round the catch, else normal |
| Frame | still, the widest view | still, just wide enough for the batter and the catcher |
| Only with `--zoom` | slow push-in to 1.3x, starts at the hit | one move to the catcher, finished before the ball arrives |
| Cuts | hard cuts | one unbroken take from bat to hands |
| Score strip changes | when the ball meets the net | just after the catch |

Picture: 1080x1920, 30 fps, bt709, levelled, camera colours with saturation 1.2 on the match picture only, never on the strip.
Sound: only the raw match sound at the same moment, moved by the measured delay; it runs on at normal speed through the slow part.
-15 LUFS, true peak at most -1.0 dBTP. No music, no effects.

## Fields of story.json

Times are seconds after the hit. Windows are `[centre x, centre y, width]` in levelled recording pixels.

- both: `contact` (picture time of the hit), `crack` (sound time of the hit), `pre`, `from` (widest window), `what`, `ref`
- both: `still` (the one window of a still shot; change it to frame closer). Without `still` the shot zooms and needs the zoom fields
- batting: `net`, `post`; zoom: `push` [start, end of zoom], `to` (last window)
- catch: `catch`, `end`, `slow` [from, to], `him`; zoom: `zoom` [from, to], `w` (width at the catcher), `lead` [[t, dx]], `lift` [[t, dy]]
  (`lift` below 0 leaves room above him for the ball)

## How far to trust it

Measured on one tournament (one phone, floodlights, 4K, yellow ball), five players:

- Moment of the hit from the sound, and the batter: right on all 30 and 26 balls that were checked by eye.
- Time at the net: within 0.07 s on 5 of 7 known hits, one 0.15 s wrong, one not found. Without a time it uses the usual one.
- Catcher: 5 of 6 known catches right, time within 0.12 s. The sixth was marked as not sure. Some of the six were used to tune it.
  On three new players all 4 catches were marked as not sure. So expect to answer catches of a new player.
- No wrong man was accepted as sure in these tests. The number of tests is small: always look.
- Team mates in the same kit look alike at the far end. There the ball and the shirt number decide.
