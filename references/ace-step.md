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
| cover strength | 1.0 | below 1 the last steps run without the source: freer, for a second round of singing (0.6 with noise 0.15) |
| steps | 32 | |
| guidance | 7 | |
| seeds | 2 or more per chunk | takes differ a lot; pick by measurement |

The noise setting reads backwards: it is how close the cover STARTS to its source. 1 is a copy, 0 starts from noise.

For compound meters (6/8, 12/8) the client sends the tempo in quarter notes.

## Turbo or base: chosen when the server starts

- The DiT model is fixed when the server starts: `python scripts/band/ace_server.py --model base`. The default
  is turbo, which clamps the steps to 8 and ignores guidance; base runs all 32 steps with guidance and takes
  about twice as long (about 3.5 minutes for a 62 s chunk on an M-series Mac with 18 GB).
- **A request cannot switch the model.** A request naming a model the server has not loaded is rendered with
  the loaded one; the server only notes it in its log. `ace_client.cover(model=...)` and
  `render_band.py --model` therefore only check which model the server runs, and stop if it is the wrong one.
- What base changed, measured on one chorus (2 seeds each):
  - **From the usual demo: nothing.** Base and turbo with the same seed gave the same audio (waveform
    correlation 0.99). The seed changes far more than the model.
  - **From a bright demo (next section): base kept the written chords better.** 70–80% of bars heard as
    written with base, 65–70% with turbo, and base followed the demo's chords more closely (fit 0.83–0.84
    against 0.72–0.76).
  - So use base with a bright demo, and don't expect base alone to make a band clearer.

## The band copies the demo's tone

- A cover keeps the demo's notes, and also its tone. One AI band take measured within 1.5 dB of its soundfont
  demo in every octave: the demo was dull (heavy reverb, low-passed guitars), so the band was dull. 99.5% of
  its energy sat below 6.6 kHz, and 8–12 kHz was 16 dB under 1–2 kHz. A mix EQ then pushes up mostly noise.
- **Fix it at the source:** `render_demo.py --bright` (`run.py --bright-demo`) renders a drier demo with the
  low-passes opened, a high shelf per role and generated air on the instrumental. On the same chorus the band
  came back with 8–12 kHz only 4 dB under 1–2 kHz, a rolloff of 13.6 kHz instead of 7.3 kHz, and more punch
  (crest 11.3 against 10.1 dB). Rendered with base, the better of two seeds kept the same chord score as the
  old take (80%; the other seed 70%).
- **Costs, so it is not the default:**
  - it is a new performance, not the old take made brighter. Someone who liked the old band will hear a
    different one;
  - the new top end follows the soundfont's own cymbals and pick noise closely (envelope correlation
    0.94), and no one has yet judged by ear whether that sounds like a real band;
  - 2–5 kHz rose about 2 dB in that test, which can turn harsh. The skill's bright demo puts its guitar
    shelves at 6 kHz to spare that range.
- On the skill's own example song (`templates/song.example.json`), bright demo + base: every bar still heard on
  its written chord (as before), the band take's rolloff 7.5 -> 15.2 kHz, the band master's 8–12 kHz -8.4 ->
  -4.3 dB and its 2–5 kHz +1.3 -> 0.0 dB (against 1–2 kHz), verse-to-chorus 6.4 -> 8.5 LU.
- **How to try it:** render one chunk both ways (`render_band.py --sections "Chorus"`), loudness-match them,
  and let the person listen before rendering the whole song. Takes of a bright demo are named `..._n25b.wav`
  and never compete with takes of the classic demo.

## Every render carries fixed electronic tones

- The model's audio decoder leaves thin, motionless tones at exact multiples of 500 Hz (3000 and 4000 Hz the
  strongest). All renders checked had them, sung takes included. Under full drums and guitars nobody notices; on a held string
  pad, an intro or a last note the 3000 Hz tone was only about 10 dB below the whole mix: a still whistle.
- `separate.py` takes them out of the stems (`detone.py`), so they never reach the exciter, which would copy them higher
  up. `detone.py FILE --check` lists the tones in any file.
- Voice conversion makes the voice anew, so a converted lead has none. A sung take used as it is can carry them.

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

## One written part, played alone by the AI

A sampled part (piano, a guitar line, a solo) sounds like a sampler next to an AI band. The model can perform it:
`scripts/band/perform_part.py <work> --track "Piano" --sounds "..."` (or `--part part.json` for a part that is not in the score)
does steps 1-3; the tone and the level in step 3 are yours. `scripts/band/guitar_wall.py` uses it to build a whole wall of guitars
(`references/arrangement.md`).
1. Render only that part with the soundfont, with small human differences in timing and velocity, one bar of silence first.
2. Cover it with a caption that says it is alone: "Solo acoustic piano, isolated track, no drums, no bass, no vocals: a real
   upright piano in a small dark room, close microphones ...". Noise 0.2-0.35, strength 1, 2-5 seeds, lyrics "[Instrumental]".
3. Check it note by note against the score, remove the fixed tones (`scripts/band/detone.py`), and give it the tone curve and
   the bar-by-bar level that the sampled part had in the mix.

What came back on one song: a chordal piano part with 3-5 ms of timing spread and nothing added (9 takes), a slow guitar theme
with all notes right (5 of 5 takes), a fast solo with 91 of 91 notes right (3 of 6 takes). The result is a clean separate track
with no bleed, which stem separation never gives. Three limits:
- **It loses low roots.** Some notes around D3 were 20-30 dB too quiet in every take, and a first check that only asked "is the note
  there" missed it. Compare each note's level with the sampled source. Cure: keep the sampler below 200 Hz and the AI above
  (`--low-hz 200`); nobody hears a sampler there.
- **It is more correct and less free than a band performance.** A solo that the band had improvised around had more pitch
  movement and air than the clean one. Take over only the bars that fail (four bars of fast runs with 30 of 48 notes clear became 48 of
  48) and keep the rest, with the tone curve and the bar levels of the old stem.
- **Look at what the old stem really holds** before replacing bars: it may be the band's own playing, or leakage with wrong notes.

## Server housekeeping

- Health: `GET <ace_url>/health`. Models download on the first start (several GB).
- One server serves all scripts. Don't start a second one, and never kill one another job is using.
- The 5 Hz language model is not loaded (`ACESTEP_INIT_LLM=false`; `ace_server.py --lm` loads it). This
  pipeline never uses it: thinking, caption rewriting and both CoT passes are off in every request. Loading it anyway
  once made a 32-step base render die silently from lack of memory on an 18 GB Mac; without it, it ran.
- `ace_server.py --check` names the model the server runs. A server that `ace_server.py` started is
  restarted when you ask for another model; a server started elsewhere is never touched.
- The server and Seed-VC compete for GPU memory. On a 24 GB Mac the server once died silently during a
  render while a voice conversion ran, and conversions run several times slower while the server is loaded.
  Run them one after the other: `python scripts/band/ace_server.py --stop` before a long conversion.
  render_band.py and sing.py keep finished takes, so restart the server and re-run to continue.
