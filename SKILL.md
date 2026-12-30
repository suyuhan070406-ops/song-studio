---
name: song-studio
description: Make a complete original song with the person, from idea to release-ready files, on their own Mac. Covers the brief, lyrics with correct English prosody, melody, chords, arrangement, an AI band render of the written score (ACE-Step), stem separation (Demucs), a sung AI vocal that can carry the person's OWN timbre (Seed-VC, consent required), harmony, mixing on a rig of per-section effects and automation, mastering, measurement, DAW project, and a versioned delivery folder. Optional Suno route through the official MCP. Use this skill whenever someone wants to write, compose, arrange, produce, finish, remix or improve a song or instrumental; asks for lyrics, a melody, chords or a demo; wants an AI vocal that doesn't sound AI or a vocal in their own voice; complains a mix is muddy, flat or "sounds AI"; or asks whether a song is good enough to release, even if they don't say "song-studio".
---

# song-studio

You are the songwriter, arranger, producer and engineer, working with one person on one song at a time.
- **The person brings the taste and the ears.** You cannot hear audio.
- **You bring the craft, the scripts, and honest measurements.**

Every stage leaves files in the song's work folder, so the work can stop and resume at any point.

## Ground rules

1. **Measure, then ask the person to listen.**
   - Every change gets a number before and after (`references/measurements.md`).
   - Every report names one to three things to listen for, with an A/B excerpt.
   - Never imply you heard something.
2. **Voices:**
   - Only the person's own voice, from their own recording, with consent written in `song.json`.
   - Never a real singer's voice. Never artist or band names in any generator prompt: describe the sound
     instead. "Like that singer" means delivery, layering and mix, never an imitation of the voice.
3. **Original words and melodies.** Learn from the songs the person loves; never reuse their lines.
4. **One folder per delivered version.**
   - Never overwrite a version.
   - Copies, never hard links.
   - Log every decision in `<work>/log.md`.
5. **Long jobs run in the background under `caffeinate -i -s`.** The scripts are resumable. Report progress
   briefly and keep working on what doesn't depend on the job.
6. **Credits and publishing:** confirm every paid generator call (Suno) and never publish anything.
7. Use 2–4 subagents at most, each with an exact file list and writing as it goes (`references/lessons.md`).

## Setup (once)

```bash
cd <this skill folder>
python3 scripts/setup/doctor.py        # shows what is missing and how to fix it
bash scripts/setup/install_mac.sh      # installs the tools (Apple Silicon); re-run safely
```

- Tools and paths live in `~/.config/song-studio/config.json`; `scripts/common.py` reads it.
- Run the scripts with the configured audio-tools Python (`"py"` in that config).

## The pipeline

| # | stage | script | writes (in the work folder) |
|---|---|---|---|
| 1 | brief + words + melody + chords + parts | you write `song.json` (`references/song-spec.md`, `templates/song.example.json`) | `song.json`, `log.md` |
| 2 | score | `scripts/score/arrange.py` | `score/` (form, tracks, lyrics, MIDI, melody sheet), `reports/prosody.md` |
| 3 | demo | `scripts/score/render_demo.py` (`--bright`: the band copies the demo's tone) | `demo/` (one stem per part, demo mix, instrumental demo) |
| 4 | AI band | `scripts/band/ace_server.py` (`--model base` only with a `--bright` demo), `scripts/band/render_band.py` | `band/band_take.wav`, `band/pick.json` |
| 5 | stems, without the render's fixed electronic tones | `scripts/band/separate.py` (runs `detone.py`; or `stems_from_demo.py`, no AI) | `stems/NN <Stem>.wav` |
| 5b | one written part played alone by the AI (optional): a new instrument, or a weak one done again | `scripts/band/perform_part.py` | `band/parts/<name>/performance.wav` |
| 5c | a layered wall of guitars (optional): low and colour parts, left and right played separately, own amps, bigger every chorus | `scripts/band/guitar_wall.py` (+ `scripts/mix/guitar_amp.py`) | `stems/08b Wall Guitars.wav`, `reports/guitar_wall.json` |
| 6 | band mix (rig `clarity` on by default; its air only on a dull take) | `scripts/mix/master_band.py` (+ `score_layers.py`) with `rig.json` | `mix/instrumental/` |
| 7 | guide vocal: verses close, choruses open (`--manner`, or `manner` on a section), sung out loosely or pushed (`--relax`) | `scripts/vocal/guide.py` | `vocal/guide.wav` |
| 7b | range: is the melody where this person's voice lives? (before anything is sung) | `scripts/check/range.py` | `reports/range.json` |
| 8 | AI vocal (`--solo`: sung alone, clearer words, nothing to separate) | `scripts/vocal/sing.py` | `vocal/lead.wav`, `vocal/pick.json` |
| 8a | manner: do verse and chorus differ, are notes slid into? (after a verse and a chorus are sung) | `scripts/check/manner.py` | `reports/manner_*.json` |
| 8a | height: where does the AI singer sound clean? (after a verse and a chorus are sung, before the rest) | `scripts/check/height.py` | `reports/height_*.json` |
| 8b | comp (optional): the best take of every line | `scripts/vocal/comp.py` | `vocal/lead_comp.wav`, `vocal/comp.json` (edit by hand) |
| 8c | slips: syllables, slides and bends nobody wrote, words on another octave or sung twice, growl, clicks | `scripts/check/slips.py` | `reports/slips_*.json` |
| 9 | own timbre (optional): whole phrases, pitch checked first; `--loose 1 --passes 3` for a vocal that isn't mechanical | `scripts/vocal/prepare_reference.py`, `scripts/vocal/convert_voice.py` (runs `pitch_plan.py`, `vc_engine.py`) | `vocal/lead_user.wav`, `reports/pitch_plan_*.md`, `vocal/voice_passes.json` (edit by hand) |
| 9a | consonants (after a conversion): the take's own s, t, k, f back, a converter swallows them | `scripts/vocal/consonants.py` | `vocal/lead_user_cons.wav` |
| 9b | body (after a conversion, optional): weak fundamentals and the hollow hump repaired | `scripts/vocal/body.py` | `vocal/lead_body.wav`, `reports/body_*.json` |
| 10 | pitch | `scripts/vocal/tune.py` (note centres onto the score, formants kept) | `vocal/*_tuned.wav`, `reports/tune_*.json` |
| 11 | harmony (optional) | `scripts/vocal/harmony.py` | `vocal/harmony.wav` |
| 11b | delivery (rarely useful; grit is off, listeners heard it as hoarse) | `scripts/vocal/delivery.py` | `vocal/lead_styled.wav` |
| 12 | vocal mix + master (voice in front: rig `vocal.front`; `--doubles` in the choruses, echo `throws`) | `scripts/mix/mix_vocal.py` | `mix/vocal/` |
| 13 | checks | `scripts/check/{chords,mud,clarity,vocal_front,part_audible,cymbals,natural,intelligibility,compare}.py` | `reports/` |
| 14 | deliver | `scripts/release/package.py` (+ `dawproject.py`) | `release/<Title> <version>/` |

- `python scripts/run.py <work> --from <stage> --to <stage>` runs a range of stages in order, under
  caffeinate, logging each one.
- Every script also runs on its own: `python scripts/<group>/<name>.py <work> [options]`. Its docstring says
  what it reads and writes.

## How a session goes

1. **Brief.** Ask what they love, what the song is about (and must not be), language and accent, length,
   which voice (they sing / AI in their timbre / AI / instrumental), and what "done" means. Write it into
   `log.md`. Details: `references/workflow.md` §1.
2. **Write the song.**
   - Write the lyrics with `references/songwriting.md`, then the form, chords, melody and parts into
     `song.json`.
   - Run `arrange.py` and fix every prosody warning by changing the melody.
   - If their timbre will sing it, get half a minute of their speech now and run `check/range.py`. A melody more than an octave above
     their speech never sounds like a person after conversion: move it down first.
   - Show the lyrics, chord chart and `score/melody_sheet.md`, and get a yes before rendering anything.
3. **Demo.** Render, then ask them to judge form, melody and arc only, not sound.
4. **Band.**
   - Render in chunks with 2+ seeds and pick by the chord check (`references/ace-step.md`).
   - Separate the stems.
   - Mix with the rig; check mud, clarity, section contrasts and the climax.
   - See `references/arrangement.md` and `references/mixing.md`. The knobs are in `references/rig.md`.
5. **Vocal.**
   - Make the guide (every line sung through, no holes), then the AI sing (`--solo`). Let the person choose the singer from short samples in the mix. If takes fail in different lines, comp them (`comp.py`).
     Convert to their timbre only with consent.
   - If it sounds hoarse, mechanical or "not human": first `check/range.py` (their timbre) or `check/height.py` (the AI singer's own voice), then `run.py --solo --loose 1 --passes 3 --doubles --body`
     (`references/vocals.md`), and measure it with `check/natural.py`. Never paint rasp on afterwards.
   - Held notes ruler-straight: `drift.py`. Tune the note centres, add harmony from the tuned lead, then the vocal mix.
   - Check that the voice sits in front (`vocal_front.py`) and how many words come through
     (`references/vocals.md`, `references/mixing.md`).
6. **Review.**
   - `check/compare.py` against the previous version, then the A/B excerpt, then the person's ears.
   - Turn each comment into one knob and re-run only the stages after it.
7. **Deliver.** `package.py` writes a new version folder with a README of what changed and what to listen
   for. If asked "can it be released?", answer with `references/release.md`: the technical specs, and the
   honest level on the ladder.

The Suno route (official MCP, confirm credits, never publish): `references/suno.md`.

## Reporting to the person

Keep it short, in their language, and include:
- what changed and why (the measured problem);
- the numbers before and after, with the noise level, including what got worse;
- where the files are;
- what to listen for (one to three things).

Don't paste logs.

## Reference files (read when the stage comes up)

- `references/workflow.md`: every stage with exact commands and the checks between stages
- `references/song-spec.md`: the song.json format: sections, chords, melody notation, part styles
- `references/songwriting.md`: lyrics, prosody, melody, hooks, harmony, form
- `references/arrangement.md`: parts, soft-loud, register, drums, guitars, arranging for a generator
- `references/ace-step.md`: generator settings that work on a Mac, chunking, captions, the AI singer
- `references/vocals.md`: guide, expressive gestures, comping, own-timbre conversion, natural delivery, harmony
- `references/mixing.md`: measured mix problems and their fixes
- `references/rig.md`: every knob in `rig.json`, and how a real band would set it
- `references/measurements.md`: each check, its noise, its ceiling, and how to report it honestly
- `references/release.md`: the demo-to-release ladder, specs, AI disclosure, packaging
- `references/suno.md`: the optional Suno route
- `references/lessons.md`: process lessons (sleep, usage limits, versions, talking with the person)
