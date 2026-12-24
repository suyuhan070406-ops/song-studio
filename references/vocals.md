# Vocals

## The options, best first

1. **The person sings it.** A phone in a quiet room is enough. This fixes performance, timbre and
   intelligibility at once, and it removes every lossy step below. Even after all the work on AI vocals,
   this stays the biggest single improvement. Offer it every time: deliver `score/melody_sheet.md`,
   `vocal/guide.wav`, the timed lyrics and the instrumental.
2. **AI vocal converted to the person's own timbre.** Needs their own recording and their explicit consent.
3. **AI vocal.**
4. **Instrumental only.**

Hard rules:
- Never convert to anyone's voice but the person's own, recorded by them.
- Never name a real singer in a prompt.
- A common wish is "the voice just must not sound AI; judge the music". Work on the music, and on the
  vocal only until it stops sounding machine-made.

## The chain

```
TTS words -> WORLD pitch to the notes (guide) -> expressive gestures -> ACE-Step sings over the band
  -> Demucs separates the vocal -> scored, best take per chunk (or per line: comp) -> gated to the notes
  -> (pitch plan checked against the score -> Seed-VC: own timbre)
  -> harmony from the lead -> vocal chain + mix
```

Every arrow loses a little. Keep the chain as short as the deliverable allows.

## The guide (`scripts/vocal/guide.py`)

- macOS text-to-speech speaks each word with a standard-accent English voice. Pick by accent, not by the
  person's accent: "learn my timbre, not my pronunciation" is a common request.
- WORLD (pyworld) replaces the pitch with the written note and stretches the vowel to the note length,
  keeping consonants at their natural length so words stay clear.
- Measure it before using it: the guide should have 98–100% of its pitch within 50 cents of the notes.

### Why the guide needs to be expressive

The AI singer copies the guide's pitch movement. With a guide whose vibrato is one fixed 5.5 Hz template,
the finished vocal's fine pitch movement measured almost identical to the guide (12–13 vs 10–12 cents).
No phrase sounded like the singer chose to push it. That is a large part of what people hear as "AI".

The expressive guide designs each note:
- vibrato that differs per note in rate and depth, and straight notes;
- scoops up into stressed notes;
- glides scaled to the interval, and overshoots;
- falls at some line ends;
- timing pushed or dragged by up to about 45 ms;
- a loudness arc per line, and breaths between lines.

One re-sing with this guide, compared with the template guide:
- onsets that scoop up rose from 24% to 34%;
- vibrato depth went from about 39 to 71 cents;
- the pitch-on-notes score fell by 3–12 points, partly because deep vibrato counts as "off".

Whether that reads as human or as wobbly is an ear decision. Make an A/B excerpt and ask.

## Singing (`scripts/vocal/sing.py`)

See references/ace-step.md:
- guide about +3 dB over the band;
- noise 0.25;
- chunks start a bar early;
- 2 seeds per chunk;
- pick by measurement;
- gate to the written notes (0.12 s before, 0.35 s after, -40 dB floor), so breaths and bleed between phrases
  don't build up.

## Comping line by line (`scripts/vocal/comp.py`, optional)

Takes fail by the line, not by the chunk: the best take overall can still swallow a word that another take sings
clearly. Sing with 4 or more seeds, then comp:
- Every line of every take is scored: words heard (three Whisper passes with different padding), notes on the
  written pitch (an octave off is off), notes lost.
- The choice is in `vocal/comp.json`. After listening, change a line's `take`, run `comp.py` again: it only
  rebuilds. `"keep": true` protects a line when choosing again with `--choose`.
- Lines are joined at the quietest point between them and set to the level that line usually has.
- `--takes FILE` adds other song-aligned vocals, such as the person's own singing.
- `--reuse` lets a line come from the same words and notes elsewhere in the song. The same recording twice can be
  noticed, so ask the person.
- The scores of the chosen lines flatter the comp (the best of several noisy readings). Judge it by the last
  lines printed, which measure the finished file.
- The result is `vocal/lead_comp.wav`. Convert or tune that file (`--source` / `--lead`), or use `run.py --comp`.

## The person's own timbre (`scripts/vocal/convert_voice.py`)

- **Consent:** the spec's `vocal.user_voice.consent` must say, in words, that this is their own voice.
  `prepare_reference.py` and `convert_voice.py` refuse otherwise.
- **Reference:** 30 s to 6 min of their voice; speech works, clean singing works better. Cut silences and
  noise out (`prepare_reference.py`).
- **Whole phrases.** The model sees 30 s at a time, prompt included. Seed-VC's own `inference.py` fills up to 25 s of
  that with the reference, so the song is converted in pieces of about 5 s with seams inside words, and words
  vanish there. Here (`vc_engine.py`) the prompt is about 9 s of the reference, while the voice print still
  comes from all of it, and every window is a group of whole lines (20 s at most), cut where the take is quietest.
  `--plan` prints the windows.
- **Pitch checked before, not repaired after** (`pitch_plan.py`). The model sings the pitch it is given, so a
  detector's octave slip becomes a real octave drop. The plan folds octave slips back, moves each note's centre
  90% of the way to the written pitch by one constant shift (scoops and vibrato stay), and bridges short holes.
  - Read `reports/pitch_plan_<take>.md`. "Notes with no sound" are missing in the take itself: no conversion brings
    them back, so take the line from another take (comp).
  - "Set to the score" means far off: check that the word is right.
- **Harmony from the model:** `--harmony` converts the same take with the curve moved by the written interval
  (`vocal/harmony_user.wav`). The alternative is `harmony.py`, which needs no second conversion.
- If the converter cannot run, it stops and says why. `--engine inference` is the older way, for comparison only.
- **Seed-VC zero-shot,** f0-conditioned, 40 steps, cfg 0.7:
  - Speaker similarity to the person typically moves from about 0.64 (the AI singer) to 0.68–0.70.
  - For scale, two recordings of the same person score about 0.90 against each other. "Sounds like them"
    is a range, not a switch.
- **Fine-tuning on a few minutes of speech is not worth it.** Training on 6 minutes reached 0.735 similarity,
  against 0.730 zero-shot. Meanwhile pitch on the notes fell from 91% to 84% and words were lost: it
  overfits. Better reference audio (their singing) helps more.
- **Time:** conversion is slow, about 30 s of machine time per second of vocal on an M-series Mac. Run it in
  the background under `caffeinate`.
- **Pitch readings of converted voices:** the pitch tracker sometimes reads a thin or converted voice an
  octave high, so trust the octave-tolerant pitch figure (`pitch_within_50c_oct`) for converted vocals.
- **Measure the converted vocal per chunk,** then judge on the mix. `vocal/voice_report.json` also counts notes on
  pitch, an octave off and lost, before and after. Conversion can cost words in one chunk.
  In one case words recognised in the vocal alone fell from 72% to 52%, while the same chunk in the finished
  mix improved. The mix is what people hear.

## Pitch: correct the note centres, keep the singer (`scripts/vocal/tune.py`)

An AI-sung or voice-converted lead lands most notes, but leaves some 20–60 cents flat or sharp. Those sound
"out of tune" much more than vibrato does. tune.py fixes them against the score:
- **The centre of each note** (the median of its held middle) is pulled onto the written pitch: 90% of the way
  by default, so it stays human. Notes within 6 cents are left alone.
- **Scoops, vibrato, glides and falls are untouched,** because the whole note moves by one amount.
- **Rubber Band does the shifting,** through pedalboard, with formants preserved, so the voice doesn't turn
  robotic. Timing, level and word clarity come out unchanged.
- **Notes 1–3 semitones off and held steadily** are treated as wrong notes and corrected fully.
- **Notes further off are listed with their times** for the person to check by ear. They may be real wrong
  notes, which need a re-sing, or pitch-tracker errors.

Measured:
- a converted full-length lead: notes within 10 cents 69% → 84%, median error 4.9 → 2.5 cents;
- a short AI lead: 81% → 94%.

Run it before the harmony, so the harmony is built from the tuned lead. After a whole-phrase conversion most notes are
already on the score, so expect it to change little.

**Do not narrow vibrato with a pitch shifter.** It was tried and made the pitch worse: a 5 Hz wobble can't be
followed at Rubber Band's 21 ms update rate. If the vibrato is too deep, make a calmer guide and re-sing.

## Harmony (`scripts/vocal/harmony.py`)

- The harmony is made from the lead itself: WORLD moves each note to the written harmony pitch and keeps the
  spectral envelope. It is the same voice, never a chipmunk, and it changes notes where the singer does.
- It follows the lead's vibrato. A deep-vibrato lead gives a harmony with less time "on" the exact pitch
  while the median error stays small (about 4 cents). That is fine.
- Mix it about 6 dB under the lead, slightly off-centre. If it costs intelligibility, lower it to about 8 dB
  under.

## In the mix

See references/mixing.md. The converted voice tends to sound boxy and dull: too much 250–1000 Hz, too little
2–4 kHz, and nothing above 12 kHz. The vocal chain in rig.json fixes most of it.
