# Cricket Video Editor

An agent skill that turns a long cricket recording into a short vertical story of one player, ready for Instagram or YouTube Shorts.

Put your phone upright on a tripod behind the stumps and record the whole match. Then tell your coding agent:

> Make a batting story of Player One from match 1

You get a finished 8 to 20 second video. It works with Claude Code and with other agents that load `SKILL.md` skills and can look at pictures. The scripts also work on their own from a terminal.

## What it does

1. **Finds the hits.** It listens for the crack of the bat.
2. **Finds the player.** It compares clothes, build and position, and uses your ball list when you have one. There is no face recognition.
3. **Follows the ball**, to know when it meets the net and who catches it.
4. **Cuts.** A batting shot starts half a second before the hit and stops just after the ball meets the net. A catch is one unbroken take.
5. **Frames.** Each shot has one still frame. A catch is framed so that the batter and the fielder both fit. Ask for a zoom if you want one.
6. **Slows down** only about one second round a catch. The rest is normal speed.
7. **Keeps the real match sound.** It adds no music and no effects.
8. **Checks the result** and makes one review page, so you can confirm that it is the right player.

The video is 1080x1920 at 30 fps. If you have a score strip, you get one version with it and one without.

## What you need

- A **vertical** recording from a phone that does not move, at about 30 fps, with sound. 4K is best, because catches are cropped closer.
- The camera behind the batter, as in turf or box cricket with a net.
- Python 3.10 or newer, and `ffmpeg` with `ffprobe` (version 5.1 or newer).
- A few GB of free memory and disk space.

## Install

Clone it once:

```bash
git clone https://github.com/DhananjayBhosale/cricket-video-editor.git ~/cricket-video-editor
```

**Claude Code**, as a skill (gives the command `/cricket-video-editor`):

```bash
mkdir -p ~/.claude/skills
ln -s ~/cricket-video-editor/skills/cricket-video-editor ~/.claude/skills/cricket-video-editor
```

**Claude Code**, as a plugin:

```text
/plugin marketplace add DhananjayBhosale/cricket-video-editor
/plugin install cricket-video-editor@cricket-video-editor
```

**Codex:**

```bash
mkdir -p ~/.agents/skills
ln -s ~/cricket-video-editor/skills/cricket-video-editor ~/.agents/skills/cricket-video-editor
```

On Windows, copy the folder `skills\cricket-video-editor` to `%USERPROFILE%\.claude\skills\` instead of linking it.

## Use it with an agent

Tell the agent where the recording is and who the player is:

```text
/cricket-video-editor Player One, match 1, batting and catches. The recording is ~/Videos/match.mov
```

The first time, the agent sets up a project folder and measures your camera. After that, one sentence is enough:

| You say | You get |
|---|---|
| `Player One match 1, batting` | the best fours and sixes |
| `Player One match 1, catches` | the catches, in slow motion |
| `Player One match 1, catches with zoom` | the picture moves to the fielder before the ball arrives |
| `Player One match 1, one mixed story, 10 seconds` | both in one short video |
| `only sixes` | a story without fours |
| `leave out the second ball` | the same story without it |

Without a ball list, also give the rough time of each ball ("sixes at 6:52 and 7:35").

## Use it from a terminal

These commands are for macOS and Linux. On Windows, use `.venv\Scripts\python.exe` and full paths.

**1. Make a project folder and install the packages**

```bash
mkdir -p ~/my-match/models && cd ~/my-match
python3 -m venv .venv
.venv/bin/pip install -r ~/cricket-video-editor/requirements.txt
alias cricket='.venv/bin/python ~/cricket-video-editor/skills/cricket-video-editor/scripts/clips.py -p .'
```

**2. Download the two models** (143 MB; one finds people, one compares whole figures)

```bash
curl -L -o models/yolox_s.onnx https://huggingface.co/opencv/object_detection_yolox/resolve/main/object_detection_yolox_2022nov.onnx
curl -L -o models/person_reid_youtu_2021nov.onnx https://huggingface.co/opencv/person_reid_youtureid/resolve/main/person_reid_youtu_2021nov.onnx
```

**3. Set up the camera, once for each recording**

```bash
cricket new --rec A=match.mov     # writes project.json
cricket view A 1200               # draws the settings on the picture at 1200 s; edit "views" in project.json until they fit
cricket sync A 410 3600 7200      # three clear hits; shows how late the sound is
```

[setup.md](skills/cricket-video-editor/references/setup.md) explains what to look for in each picture.

**4. Make the story**

With a ball list ([example](examples/balls.csv)): save it as `balls.csv` in the project folder, set `"balls": "balls.csv"` in `project.json`, then:

```bash
cricket auto "Player One" --match 1 --kind bat
```

Without a ball list, give the times in seconds:

```bash
cricket auto "Player One" --kind bat --time A@412 A@455.5
```

**5. Look at the review page before you share the video**

The command prints its path: `stories/NAME/sheets/review.jpg`. Every row must show the same, right player. The videos are in `stories/NAME/out/`.

## Two modes

| | `--mode compute` (default) | `--mode ai` |
|---|---|---|
| Who finds the catcher | your computer searches every picture | the agent looks at one picture per catch |
| When it is not sure | leaves the ball out and tells you | asks |
| Good for | little AI use | speed, or many catches |

For batting only, both modes do the same work.

## How well it works

It was tested on one tournament: one phone, 4K, floodlights, a yellow ball, on a Windows computer.

- **Moment of the hit:** right on all 30 balls checked by eye.
- **Batter:** right on all 26 balls checked by eye.
- **Catcher, 6 known catches:** 5 right, 1 marked as not sure. Some of these were also used to tune it.
- **Catcher, 3 new players:** all 4 catches were marked as not sure, so a person or the agent must choose.

It never took a wrong player as sure in these tests, but the number of tests is small. Always look at the review page.

**Known limits**

- Batting works almost by itself. Expect to help with most catches of a new player.
- Another ground, phone or ball colour needs its own settings.
- A batter who walks far to the side can partly leave the picture.
- macOS and Linux should work, but a full story was only made on Windows.

## Privacy

- The scripts work on your own computer and upload nothing. The two model downloads are the only network step.
- If you use an AI agent, the pictures that it looks at go to the company that runs that agent.
- There is no face recognition.
- Player pictures, ball lists and videos stay in your project folder. `.gitignore` keeps them out of this repository.
- There is no sample video here, because the test recordings show real people.
- Ask the players before you publish a video of them, and ask the parents of children.

## Files

| Path | What it is |
|---|---|
| [SKILL.md](skills/cricket-video-editor/SKILL.md) | instructions for the agent, all commands and cut rules |
| [setup.md](skills/cricket-video-editor/references/setup.md) | camera, sound delay, ball list, score strip |
| [remote.md](skills/cricket-video-editor/references/remote.md) | run the heavy work on another computer over ssh |
| [scripts](skills/cricket-video-editor/scripts) | the Python code |
| [examples/balls.csv](examples/balls.csv) | a ball list with made-up names |

## Licence

[MIT](LICENSE). The two models are downloaded separately from the OpenCV collection on Hugging Face and have their own licence (Apache-2.0).
