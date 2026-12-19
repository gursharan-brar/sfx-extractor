# CLAUDE.md: working with captioncut in an agent session

This repo turns sound-effects demo reels into a named SFX library. Each sound is
cut out and named by the caption on screen while it plays. Follow this workflow
every time; the user should not have to explain it.

## Ground rules

- Input is local video files the user attached or saved. Never download reels
  (Instagram, TikTok, YouTube or anything else): it breaks those platforms'
  terms, and the session's shell cannot reach them anyway. If the user asks
  for a download, tell them to save the reel themselves and attach it.
- A sound's name always comes from its on-screen caption. Never rename by ear.
- Never create, pitch, layer, filter, normalise or add effects to a sound.
  Volume is the only change allowed, and only at mix time (`sfx_lib.sfx(gain_db=...)`).
- Never commit audio, video, `library/` or `work/` to the repo. `.gitignore`
  already excludes them; do not force-add them.
- Never delete a pack without asking the user. Duplicates are reported, not removed.
- Every sound's `licence` stays `UNCLEAR` unless the user tells you it was
  cleared. Extracting a sound grants no rights to use it.

## Workflow

1. Set up (once per session):

       bash scripts/setup.sh

2. Find the attached reels (ask the user where they are if you can't see
   them) and extract each one:

       captioncut extract path/to/reel.mp4 --pack mioavi_part1 --creator @mio.avi --prefix p1 --title "SFX Part 1"

   For a folder of reels: `captioncut extract-all path/to/folder --creator @handle`.

3. Before trusting the cut, open the pictures with the image viewer (the Read tool):
   - `work/<pack>/region.png`: is the green box on the caption text, not on a
     watermark, handle or subtitle bar?
   - `library/<pack>/contact.png`: one cell per sound. Does each caption frame
     match the file name? Does each waveform look like one whole sound
     (clean start, tail fading out, no second sound inside)?
   - `library/<pack>/catalogue.png` if you need the whole-reel view.

4. If the region or the names are wrong, fix them in `work/<pack>/overrides.yaml`
   (see `examples/overrides.example.yaml`) and run the same `captioncut extract`
   command again. Overrides are applied on every run. Useful fixes:
   - wrong region: `region: [y0, y1, x0, x1]`, or pass `--region` once;
   - OCR typo: `rename: {"Gars": "Gears"}` (only to what the screen shows);
   - start or end slightly off: `nudge: {6: {start_ms: -20, end_ms: 150}}`;
   - one caption over two sounds: `split`; two captions for one sound: `merge`;
   - not a demo sound: `do_not_use: {9: "reason"}`.
   If text is light on a bright video, try `--threshold 200` or `--polarity light`.

5. Run the checks and fix failures with overrides (never by editing WAVs):

       captioncut verify

   Re-run extract after each fix, then verify again. If a failure is genuine
   (the reel itself has two sounds under one caption, say), leave it and tell
   the user.

6. Read the extract summary: `DUPLICATE` lines and "also flagged in other
   packs" are for the user to decide on. Report them; do not delete anything.
   "no per-sound captions, not extractable" means the reel is a music bed:
   tell the user, do not try to cut it by ear.

7. Deliver: regenerate the library README and zip the library folder.

       captioncut readme
       cd library && zip -r ../sfx_library.zip . -x '*/.*' && cd ..

   Give the user `sfx_library.zip` (WAVs, index.json, catalogue.png,
   contact.png, README.md). Do not commit it.

## Layout

- `captioncut/`: the package; one module per pipeline stage (probe, audio,
  region, ocr, captions, align, classify, dedupe, cut, index, catalogue,
  readme, verify) plus `pipeline.py`, `overrides.py`, `cli.py`.
- `captioncut/lib/sfx_lib.py`: standalone loader to copy into video projects.
- `work/<pack>/`: per-stage JSON (meta, onsets, region, ocr, captions,
  segments, classify, dedupe, verify), `audio.wav`, `region.png`, `overrides.yaml`.
- `library/<pack>/`: the cut WAVs, `index.json`, `catalogue.png`, `contact.png`.

## Developing

- `pytest -q` builds synthetic reels with ffmpeg (tests/make_fixture.py) and
  runs the whole pipeline; about 20 s on 2 CPUs. No network.
- `python scripts/make_docs_images.py` regenerates the README screenshots.
- Keep it CPU-cheap: no torch, no cloud APIs. OCR only the caption strip and
  only when it changes; do audio maths with numpy on 10 ms frames.
