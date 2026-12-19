# captioncut

Turn "sound effects demo" videos (Instagram reels, TikToks, YouTube Shorts) into
a clean, named SFX library. Each sound is cut out of the reel and named by the
caption shown on screen while it plays.

![contact sheet](docs/img/contact.png)

## How it works

1. **Read the caption first, then cut the sound under it.** A sound's name
   always comes from its caption, never from guessing what it sounds like.
2. **Cut in the silence.** Where the reel leaves silence between sounds the cut
   goes in the silence. Where sounds run back to back it goes at the quietest
   point near the caption change.
3. **Never change the audio.** No normalising, EQ, compression, pitch or
   effects. Cuts snap to zero crossings so they don't click, and each WAV is a
   bit-exact slice of the reel's decoded audio (48 kHz, 24-bit, stereo).

It runs on a laptop CPU or a 2-core cloud agent container: no GPU, no torch, no
cloud APIs. OCR runs only on the caption strip and only when the strip changes;
audio analysis is numpy on 10 ms frames. A 60-second reel takes a few seconds.

## Install

Needs Python 3.11+, ffmpeg and tesseract-ocr.

```bash
bash scripts/setup.sh          # installs ffmpeg/tesseract with apt if missing, then the package
```

or by hand: `apt install ffmpeg tesseract-ocr` (`brew install ffmpeg tesseract`
on macOS) and `pip install -e .`.

## Getting reels in

captioncut works on **local video files only**. It does not download anything
and never will: downloading from Instagram, TikTok and similar platforms breaks
their terms, and cloud agent sessions block those sites from the shell anyway.
Save the reel yourself, in a way the platform and the creator allow, and
attach the file to your session or put it in a folder.

## Use

```bash
captioncut extract reel.mp4 --pack mioavi_part1 --creator @mio.avi --prefix p1 --title "SFX Part 1"
captioncut extract-all reels/ --creator @mio.avi   # one pack per file, prefixes auto-assigned
captioncut review mioavi_part1                     # redraw catalogue + contact sheet, print the table
captioncut verify [PACK]                           # QC every cut
captioncut readme                                  # regenerate library/README.md
captioncut dedupe NEW_PACK                         # compare a pack with the rest of the library
captioncut list [PACK]
```

Every command prints a short summary table. Exit codes are non-zero only on
hard failures (missing file, ffmpeg or tesseract error, no captions found,
invalid overrides). Verify findings are reported, not fatal (`--strict` makes
them fatal).

Output:

```
library/mioavi_part1/
  p1_01_gears.wav  p1_02_door_slam.wav  ...   numbered in on-screen order
  index.json                                  versioned metadata (see below)
  catalogue.png                               spectrogram, segments shaded and labelled
  contact.png                                 one caption frame + waveform per sound
library/README.md                             one table per pack
work/mioavi_part1/                            per-stage JSON, region.png, overrides.yaml
```

### Check the work

`work/<pack>/region.png` shows the caption strip that was read:

<img src="docs/img/region.png" width="240" alt="region">

`library/<pack>/catalogue.png` shows the whole reel. Red segments are flagged
do-not-use (here a call-to-action caption and an uncaptioned outro sting):

![catalogue](docs/img/catalogue.png)

### Fix it with overrides

`work/<pack>/overrides.yaml` lets a person or an agent rename a caption, nudge a
start or end in milliseconds, split or merge segments, mark one do-not-use, or
force the caption region. `captioncut extract` applies the overrides on every
run, so fixes survive a re-run. See
[examples/overrides.example.yaml](examples/overrides.example.yaml).

## Pipeline

Each stage writes JSON into `work/<pack>/`, so a failed run can resume and one
stage can be fixed without redoing the others (`--from STAGE` forces a re-run).

| stage | does | writes |
|---|---|---|
| probe | ffprobe: duration, fps, size, audio streams | meta.json |
| audio | decode to 48 kHz / 24-bit / stereo at original level; 10 ms RMS envelope, noise floor (20th percentile), spectral-flux onsets | audio.wav, envelope.npy, onsets.json |
| region | find the caption strip: OCR a grid of bands at 1 fps, pick the confident text that *changes* (watermarks don't count), or `--region y0,y1,x0,x1` | region.json, region.png |
| ocr | 10 fps; skip frames whose strip changed < 1.2 (mean abs diff); 3x upscale, binarise at 150 with auto polarity, `tesseract --psm 7` | ocr.json |
| captions | runs of the same text (rapidfuzz ratio >= 85), drop < 0.3 s and junk, tidy casing, number repeats "Gears 2" | captions.json |
| align | start: first onset in [-0.4 s, +0.3 s] of the caption, else +6 dB over the floor; end: back to floor + 3 dB for 50 ms; back to back: RMS minimum in [-0.25 s, +0.1 s] of the next start; snap to zero crossings (2 ms) | segments.json |
| classify | flag call-to-action captions, outro stings (uncaptioned tail, or the same audio ending another reel by the same creator), music beds (stop: "not extractable") | classify.json |
| dedupe | log-mel peak-pair fingerprints against the library; reports duplicates, never deletes | dedupe.json |
| cut | `<prefix>_<NN>_<caption>.wav` | library/<pack>/ |
| index | versioned index.json | index.json |
| catalogue | spectrogram + caption frames; contact sheet | catalogue.png, contact.png |
| readme | library README tables | library/README.md |
| verify | clean start, tail decays 30 dB, single event, 0.15-8 s, no overlaps | verify.json |

## index.json

```json
{
  "schema": 1,
  "pack": "mioavi_part1",
  "creator": "@mio.avi",
  "source_title": "SFX Part 1",
  "source_file_sha256": "...",
  "extracted_with": "captioncut 0.1.0",
  "region": [1180, 1320, 60, 1020],
  "events": [
    {"id": "p1_06", "name": "gears", "file": "p1_06_gears.wav",
     "label_on_screen": "Gears", "start": 12.43, "end": 14.50, "length": 2.07,
     "cut_reason": ["onset", "silence gap"], "ocr_conf": 91,
     "do_not_use": false, "note": "", "licence": "UNCLEAR"}
  ]
}
```

Extra top-level keys (`prefix`, `duration`, `noise_floor_db`, `uncaptioned`,
`duplicate_of`) are informational. A re-run keeps any `licence` you edited.

## Using sounds in a video project

Copy [`captioncut/lib/sfx_lib.py`](captioncut/lib/sfx_lib.py) into the project
(it needs numpy and soundfile only):

```python
from sfx_lib import sfx, packs, list_sounds, set_library

set_library("path/to/library")           # or $SFX_LIBRARY, or ./library
x = sfx("gears")                         # (2, n) float32 at 48 kHz
x = sfx("p1_02", gain_db=-6)             # by id, 6 dB down
x = sfx("door slam", pack="mioavi_part1", mono=True)
x = sfx("gears", cleared=True)           # refuses anything not licensed CLEARED...
```

Keys match in this order: exact id, exact file name, file name + ".wav",
caption (any case), then part of the short name for keys over 3 characters.
Unknown keys raise `KeyError` with the closest suggestions. Sounds marked
do-not-use are refused unless `allow_flagged=True`. Gain is the only change the
loader can make; there are no pitch or effect parameters, on purpose.

## Licence and rights

The captioncut **code** is MIT licensed (see [LICENSE](LICENSE)).

**Extracting a sound grants you no rights to use it.** The sounds in a reel
belong to the person who made them. captioncut only helps you catalogue what a
reel contains. Before using any sound in your own work, get permission from its
creator (or check the licence they published it under), then record that by
setting the sound's `licence` field in index.json to a value starting with
`CLEARED`, for example `"CLEARED: licence email from @mio.avi, 2026-01-05"`.
Every sound starts as `"UNCLEAR"`, and `sfx(..., cleared=True)` refuses anything
that isn't cleared.

For the same reason this repository never contains extracted audio:
`library/`, `work/` and audio/video files are in `.gitignore` by default.

## Agent sessions

[CLAUDE.md](CLAUDE.md) describes the workflow for Claude Code sessions (setup,
extract, check region.png and contact.png, fix with overrides, verify, deliver
a zip). The repo is built for cloud sessions: 2 CPUs, no GPU, no general
internet from the shell, reels attached by the user.

## Development

```bash
pytest -q                               # builds synthetic reels with ffmpeg; ~20 s, no network
python tests/make_fixture.py fixtures/  # inspect the fixture reels
python scripts/make_docs_images.py      # regenerate docs/img from the fixtures
```

The fixtures are generated: drawtext captions (white on dark and dark on light),
noise bursts, decaying sines, a back-to-back pair, a repeated caption, a
call-to-action caption, the same 1 s sting at the end of two reels, a re-encoded
duplicate and a music bed, all with known boundaries. Tests check caption text,
cut points within 20 ms, flags, duplicate detection, the loader's key matching,
and that verify catches a deliberately bad cut.

The screenshots in this README come from those synthetic fixtures. They contain
no third-party audio or video.
