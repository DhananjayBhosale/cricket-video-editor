# Set-up of a project

## Models

Put these two files in `<project>/models/` (both run on the processor through OpenCV; no other AI package is needed). The README of the repository has the download commands. Both are Apache-2.0:

| File | Source | SHA-256 |
|---|---|---|
| `yolox_s.onnx` (finds people) | OpenCV Zoo, `object_detection_yolox` (Hugging Face: `opencv/object_detection_yolox`) | `c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063` |
| `person_reid_youtu_2021nov.onnx` (compares the whole figure) | Hugging Face `opencv/person_reid_youtureid` | `0579683334d4b9440221606dcb461656dd0dc64143b18f48faedaced9b4f580d` |

Neither is a face model. The second one looks at the whole figure at 128x256, mostly clothes and build; the head is a few pixels of it.
Compare the hash after download. Without the second file set `"reid": null`: the tool then compares clothes colours only and is less sure.

Slow motion: `"rife": null` uses optical flow from OpenCV (tested, looks nearly the same). For the best in-between pictures give the
path of `rife-ncnn-vulkan` (needs its `rife-v4.6` folder beside it). `"rife_gpu": -1` (default) uses the processor, `0` the first graphics card.

## New project

    clips.py -p PROJECT new --rec A=/path/first.mov --rec B=/path/second.mov

This writes `project.json`. The recording must be vertical, about 30 fps, with sound. All paths may be relative to the project folder.

## Camera: `view`

`clips.py -p PROJECT view A 1200` draws the settings on a picture. Edit `views` and repeat until all fit:

- `rotation`: degrees that make the crease and the posts straight.
- `wide` [centre x, centre y, width]: green box, the widest shot. The margin must be above 2 or a black corner shows.
- `crease` [x, y of his feet, height of the batter box]: red box.
- `far` [top, bottom]: blue lines, the band where fielders at the far end stand.

If the phone moved, add a second entry with `"from": SECONDS`. Look at `view` at the start, middle and end of every recording.

## Sound delay: `sync`

Phones record sound a little late, and the delay grows with time. Measure it, do not guess:

1. `sync A T1 T2 T3` with three clear hits far apart (start, middle, end; within 0.5 s).
2. On `work/sync-A.jpg` read the picture time where bat and ball meet. Between two pictures: take the middle.
3. `sync A CRACK1=PICTURE1 CRACK2=PICTURE2 CRACK3=PICTURE3`. Left-over errors above 0.02 s mean a wrong reading.

## Ball list (optional, very useful)

`"balls": "balls.csv"` with the columns `recording,time,match,innings,ball,batter,bowler,fielder,runs,out`. `time` = seconds in the
recording, near the hit; `out` holds the word "caught" for a catch. `scripts/import_balls.py` joins an official ball-by-ball export
with a list of ball times; its first lines show the columns.

## Score strip (optional)

`"strip": null` makes only the version without strip. A strip is read from a finished video that already shows the score:

    "strip": {"video": "full-match-with-score.mp4", "crop": [x, y, width, height], "offset": {"A": 0, "B": 5400.0},
              "y": 1420, "mask": "mask.png", "shadow": "shadow.png"}

`offset` = recording time + offset = time in the strip video. `y` = place of the strip in the 1920-high story. `mask` (round corners) and
`shadow` are optional pictures. Take the crop from a strip that you may use; never redraw logos.

## Other keys

`saturation` (1.2), `ball_hsv` ([[22,45,110],[50,255,255]] = yellow tennis ball; change it for another ball colour).
