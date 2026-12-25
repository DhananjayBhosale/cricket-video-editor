# Where to run it

## On this computer

Local Python environment in the project folder, not a global one:

    python3 -m venv PROJECT/.venv && PROJECT/.venv/bin/pip install opencv-python numpy scipy soundfile
    PROJECT/.venv/bin/python SKILL/scripts/clips.py -p PROJECT find "PLAYER"

Rendering decodes 4K video and needs a few GB of free memory. Follow the user's own rules for heavy jobs (lock, memory limit).

## On a stronger computer over ssh (the small computer only copies files)

Use this when the recordings already lie there. Ask the user or read the project notes for the host name and Python path.

1. Copy the scripts: `scp -r SKILL/scripts HOST:PROJECT/`. Copy them again after each change of the skill.
2. Windows: write the commands in a small `.ps1` file, copy it, run `ssh HOST powershell -ExecutionPolicy Bypass -File run.ps1`.
   PowerShell 5 has no `&&`. Put `--use "A,B"` and `--net "A=0.7"` in quotes, or the comma splits the list.
3. Copy back only sheets and finished files, and look at them here.
4. Before a render check free disk (4 GB) and free memory (2 GB). The tool already runs at low priority.
   Never stop programs that you did not start.
5. Split long work: `render STORY ID` can run separately. Never run two `find` or `identify` commands of one player at the same time:
   they write the same file (`identify` already does three balls at once). The search for a catcher is stored in
   `work/PLAYER/scan-ID-*.npz`. A new profile makes a new search by itself; after a change of `views` delete these files.

Typical times on a fast ARM laptop, 4K HEVC at 30 fps: `auto` 2.5 to 3.5 minutes for a story of 9 to 14 s. Of that, the search for one
catcher takes about 35 s, rendering 50 to 80 s, joining and checking 30 to 45 s. A second run uses the stored search.
