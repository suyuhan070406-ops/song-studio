# ACE-Step 1.5 on a Mac: what works

ACE-Step generates music from a caption plus lyrics. This pipeline uses it almost only in **cover** mode:
- the source is the soundfont demo, or the band with a guide vocal on top;
- ACE-Step re-performs that source as a real-sounding band or singer.

The written arrangement stays in charge; the model supplies the sound.

## Use the PyTorch path, not MLX

- On Apple Silicon, ACE-Step's native MLX DiT path ignores `cover_noise_strength` and `audio_cover_strength`.
  Covers come back with the right groove and the wrong chords.
- `scripts/band/ace_server.py` starts the API with the MLX DiT turned off (PyTorch on the Apple GPU). It is
  slower, but it follows the source.

## Settings that held up

| setting | value | why |
|---|---|---|
| cover noise | **0.25** | keeps the written chords. On a test song, 0.25 kept every chorus chord as written and 0.15 started losing them |
| cover strength | 1.0 | |
| steps | 32 | |
| guidance | 7 | |
| seeds | 2 or more per chunk | takes differ a lot; pick by measurement |

ACE-Step's default DiT model is the turbo one, which clamps the steps to 8 and ignores guidance. The settings
above still work with it. Steps and guidance only take effect with `--model acestep-v15-base` (slower; not
tested here). For compound meters (6/8, 12/8) the client sends the tempo in quarter notes.

## Render in chunks, pick the best take per chunk

- A single cover of a whole long song kept the arrangement but drifted off the chords: in one case only
  12% of bars were heard as written.
- Covers of whole-section chunks (about 20–75 s), scored and picked per chunk, then stitched with equal-power
  crossfades on bar lines, got close to the detector's ceiling. The ceiling is what the same detector
  measures on the score demo itself.
- `render_band.py` does this:
  - It scores every take with the chord check and a timing check against the demo, and keeps all the scores
    in `band/pick.json`.
  - It is resumable: re-running only renders what is missing.
- Rendering time on an M-series Mac is a few minutes per chunk and seed. A long song with 2 seeds is
  about an hour. Run it in the background under `caffeinate`.

## Caption and lyrics

- Caption: genre, instruments, production, mood (`style.caption`). **No artist or band names.** Tempo, key
  and meter words help a little; the cover source sets the tempo anyway.
- Lyrics: section tags in brackets, one per section, from `score/lyrics.json`. Instrumental sections get
  `[Instrumental]`. **Never start a chunk's lyrics with an `[Instrumental]` tag when the chunk has singing:**
  the words come out scrambled. Start with the first sung section's tag.

## Singing with ACE-Step (the AI vocal)

The vocal is a cover too. The source is the band with a guide vocal on top, the guide about +3 dB over the
band.
- The model copies the guide's pitch line closely, including its vibrato and wobble. **The guide must be in
  tune**: a robotic guide that was 5–12 semitones off on many notes produced a strange AI vocal. The model
  sang what it heard.
- The model also copies the guide's lack of expression. A guide with one template vibrato gives a singer that
  sounds like a machine. See references/vocals.md for the expressive guide.
- Render per vocal chunk. Start each chunk a bar early so pickups are inside it. Use 2 seeds, separate the
  vocal with Demucs, score it (pitch on the notes, words on time, words heard), pick per chunk, then gate the
  lead to the written notes.
- Typical numbers for a good take: 89–96% of the pitch within 50 cents of the notes, 77–95% of the words on
  time, 70–82% of the words recognised in the vocal alone.

## Server housekeeping

- Health: `GET <ace_url>/health`. Models download on the first start (several GB).
- One server serves all scripts. Don't start a second one, and never kill one another job is using.
- The server and Seed-VC compete for GPU memory. On a 24 GB Mac the server once died silently during a
  render while a voice conversion ran, and conversions run several times slower while the server is loaded.
  Run them one after the other: `python scripts/band/ace_server.py --stop` before a long conversion.
  render_band.py and sing.py keep finished takes, so restart the server and re-run to continue.
