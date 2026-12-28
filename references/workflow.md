# The workflow, stage by stage

Each stage has the same structure:
- what to do;
- what to show the person;
- which numbers to check before moving on.

Commands assume you are in the skill folder and `W` is the song's work folder, e.g.
`W=~/Music/song-studio/my-song`. `python` means the audio-tools Python from the config, `common.PY`.
`scripts/run.py` runs any range of stages for you; the individual scripts are listed so you can redo one step.

## 0. Setup (once per machine)

```bash
python scripts/setup/doctor.py          # what is installed, what is missing, how to fix it
bash scripts/setup/install_mac.sh       # installs what is missing; safe to re-run
```

- Models download on first use (several GB).
- The Mac must not sleep during long renders. Every long command here runs under `caffeinate -i -s`.
  Without it, an overnight job stops silently when the lid closes or the Mac sleeps.

## 1. The brief (talk first, write down the answers)

Ask, in the person's language:
- **What do you love?** Artists, songs, albums. Fine to talk about, but they never go into a generator
  prompt. Translate them into sound words: "warm tape-saturated drums, jangly clean guitars, breathy close
  vocal, analog synth pad".
- **What is the song about**, and what must it not be (e.g. "not a break-up song", "tender is fine").
- **Language of the lyrics** and the **accent** (e.g. standard American).
- **Length** and **form**, roughly.
- **The voice**:
  - AI vocal;
  - an AI vocal converted to the person's own timbre (needs their recording and their explicit consent);
  - they will sing it themselves (deliver a melody sheet, a guide vocal and an instrumental);
  - instrumental only.
- **What "finished" means to them**: a demo to sing over, a release, a handoff to another tool or person.

Write the brief at the top of `$W/log.md`. Every later decision gets a dated line there, with the numbers.

## 2. Write the song (`song.json`)

Write the lyrics first (`references/songwriting.md`). Then:
- the form;
- the chords;
- the melody, syllable by syllable, stress in capitals;
- the parts, and what each plays per section.

Format: `references/song-spec.md`.

```bash
python scripts/score/arrange.py $W      # -> score/, reports/prosody.md
```

- Fix every prosody warning by changing the melody, not the words.
- Then show the person:
  - the lyrics;
  - the chord chart;
  - `score/melody_sheet.md`;
  - one paragraph per section on what the band does.
- Lyrics and structure are cheapest to change now. Ask before going on.

## 3. Hear the arrangement (soundfont demo)

```bash
python scripts/score/render_demo.py $W  # -> demo/demo_mix.wav, demo/demo_instrumental.wav, demo/stems/
python scripts/score/render_demo.py $W --bright   # optional: a drier, brighter demo for the AI band to copy
```

- The demo sounds like MIDI. Its job is to check the form, the chords, the melody and the soft-loud shape.
  Ask the person to listen to `demo_mix.wav` for those things only.
- Optional: `python scripts/band/stems_from_demo.py $W`, then the band mix (stage 5). This hears the
  arrangement through the real mix chain without any AI render.
- The AI band copies the demo's tone as well as its notes. The classic demo gives a warm, dull band; `--bright`
  gives a band with a real top end (`references/ace-step.md`). It is not the default: try one chunk first.

## 4. The band (AI render of the written arrangement)

```bash
python scripts/band/ace_server.py                       # starts (or reuses) the ACE-Step API in the background; --check, --stop
                                                        # --model base: the full model (use it with a --bright demo)
python scripts/band/render_band.py $W --seeds 2         # covers of the demo, per chunk, best take per chunk
python scripts/band/separate.py $W                      # Demucs + score-informed split -> stems/, fixed tones of the render removed
python scripts/check/chords.py $W                      # are the written chords heard? (band take; --audio FILE for another)
```

Checks before moving on:
- Chords heard: compare with the same detector on `demo/demo_instrumental.wav`, which is the detector's ceiling
  for this song. A take far below the demo has drifted off the chords: re-render that chunk with more seeds.
- Timing: the stitched take must not drift against the score (`band/pick.json`).

## 5. The band mix

```bash
python scripts/mix/master_band.py $W                    # -> mix/instrumental/ (first run copies rig/default_rig.json to $W/rig.json)
python scripts/check/mud.py $W --mix instrumental
python scripts/check/clarity.py $W --mix instrumental
```

- Look at the section loudness and the soft-to-loud jumps in `loudness_report.json`. A chorus should be clearly
  louder than its verse: about 5–8 LU in a dynamic rock song. The climax should be the loudest section.
- Parts the AI band left out (a piano it never played) can be played back from the score into the right stem:
  `scripts/mix/score_layers.py`, configured in `rig.json`.
- Knobs: `references/rig.md`. Mixing lessons: `references/mixing.md`.

## 6. The vocal

```bash
python scripts/vocal/guide.py $W                        # sung guide (TTS words + WORLD pitch + human gestures)
python scripts/check/range.py $W                          # with their recording: is the melody in their range? Fix that first
python scripts/vocal/sing.py $W --solo --noise 0.1 --seeds 3   # the AI sings it alone; best take per chunk, then comp.py per line
python scripts/check/height.py $W vocal/lead.wav            # the AI singer's own voice: is this height clean? Compare another height before singing it all
python scripts/check/slips.py $W                          # extra syllables, words sung twice, growl: what the scores cannot see
python scripts/vocal/prepare_reference.py $W            # ONLY with the person's own recording + consent in song.json
python scripts/vocal/convert_voice.py $W                #   (stop the ACE server first: scripts/band/ace_server.py --stop)
python scripts/vocal/consonants.py $W                    # the take's own s, t, k back into the converted voice -> lead_user_cons.wav
python scripts/vocal/tune.py $W --lead vocal/lead_user_cons.wav  # note centres onto the score (or vocal/lead.wav) -> *_tuned.wav
python scripts/vocal/harmony.py $W --lead vocal/lead_user_cons_tuned.wav   # if the spec has harmony sections
python scripts/mix/mix_vocal.py $W --lead vocal/lead_user_cons_tuned.wav --harmony vocal/harmony.wav
python scripts/check/vocal_front.py $W --mix vocal          # in front of the band, or blended in?
python scripts/check/natural.py $W --reference              # human or synthetic? the lead of the mix against their own recording
python scripts/check/intelligibility.py $W --mix "$W/mix/vocal/<Title>.wav" --label vocal
```

If the vocal sounds mechanical (`references/vocals.md` has the why), the same steps with more care:

```bash
python scripts/vocal/convert_voice.py $W --loose 1 --passes 3 --doubles   # freer pitch, best pass per line, two doubles
python scripts/vocal/consonants.py $W                                        # the take's own s, t, k back
python scripts/vocal/body.py $W --lead vocal/lead_user_cons.wav              # the chest of the voice back -> lead_body.wav
python scripts/vocal/tune.py $W --lead vocal/lead_body.wav --keep-cents 20   # only what is really off, or skip it
python scripts/vocal/harmony.py $W --lead vocal/lead_body_tuned.wav
python scripts/mix/mix_vocal.py $W --lead vocal/lead_body_tuned.wav --harmony vocal/harmony.wav --doubles vocal/double_L.wav vocal/double_R.wav
```

`run.py $W --from voice --loose 1 --passes 3 --doubles --body` runs exactly this. Three passes take three times as
long as one: convert one verse and one chorus first and let the person hear them.

- Pitch on the notes and words on time are measured per take (`vocal/pick.json`).
- Words heard in the finished mix is the number that matters: about ±3 points is noise.
- Details: `references/vocals.md`.

## 7. Review with the person

- Compare with the previous version:
  `python scripts/check/compare.py $W vocal_v1 vocal` (mix folder names under `mix/`). This writes the numbers and an A/B excerpt
  (old, then new, for the two most important sections).
- Give the person the A/B excerpt and **name exactly what to listen for**: "is the vibrato human or wobbly",
  "are the s sounds harsh", "does the piano sound real next to the band".
- You cannot hear; they can. Numbers catch the obvious failures (wrong chords, muddy octaves, words lost);
  they cannot say whether it is good.
- Turn their words into one knob each (`references/rig.md`) and re-run only the stages after that knob.

## 8. Deliver

```bash
python scripts/release/package.py $W --version v1 --mixes vocal instrumental
```

- One folder per version under `$W/release/`. Never overwrite an older version: the person may prefer it.
- The package holds:
  - masters at the top;
  - stems of each mix;
  - the DAW project (`scripts/release/dawproject.py`);
  - the rig;
  - the reports;
  - a README with what changed and what to listen for.
- Copies only, never hard links: a hard-linked backup is silently changed when the original is edited.
- Before calling anything "release-ready", read `references/release.md`. It covers the honest ladder from
  demo to release, the technical specs, and AI disclosure.

## The Suno route

If the person has Suno and wants it, see `references/suno.md`. Use the official MCP only, confirm every
credit-spending call, and never publish. A common split: this pipeline writes the song (lyrics, melody, chords,
instrumental); Suno does a vocal cover of the uploaded instrumental.

## Working rhythm

- Change one thing at a time, measure, and log it. When a change makes something else worse, the log says
  which knob did it.
- Measure before fixing. Every fix in `references/mixing.md` started as a number that showed the problem.
- Long jobs: start them in the background, under `caffeinate`, and keep their output in the work folder.
  Report progress in a line or two, and finish what can be finished while they run.
- Keep agent fan-out small (2–4 agents) and have each write its files as it goes. A usage limit can stop all
  of them at once, and unsaved work is lost.
