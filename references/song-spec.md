# song.json: the song spec

One file says everything about the song that is written down: words, melody, chords, form, which parts
play what, and the sound. `scripts/score/arrange.py` turns it into notes; every later stage reads the files
arrange.py writes. A full working example is `templates/song.example.json`, a 50-second, 4/4 song.

## Top level

| key | required | meaning |
|---|---|---|
| `title` | yes | used for file names and metadata |
| `bpm` | yes | beats per minute, counted in the meter's beat unit. In 6/8, a feel of 60 dotted-quarter pulses is `"bpm": 180` |
| `time_signature` | no (4/4) | `"4/4"`, `"3/4"`, `"6/8"`, `"12/8"`, `"5/4"`... |
| `key` | no | free text, e.g. `"A minor"`. Written into metadata and the generator caption |
| `style` | yes | the sound; see below |
| `parts` | yes | the band and the vocal; see below |
| `sections` | yes | the form, in order; see below |
| `harmony_vocal` | no | `{"above_semitones": [3, 5]}`: how far above the lead the harmony may go (it picks a chord tone) |
| `atmosphere` | no | `{"sections": [...], "level_db": -40}`: tape hiss and room tone under those sections |
| `stems` | no | stem groups for separation and mixing; default in `scripts/common.py` (`DEFAULT_STEMS`) |
| `vocal` | no | the vocal pipeline; see below |

## `style`

```json
"style": {
  "caption": "indie rock, warm clean electric guitar arpeggios, fuzzy distorted guitar wall in the chorus, punchy live drums, male vocal, heartfelt",
  "exclude": "choir, autotune",
  "vocal": {"gender": "male", "range": ["A3", "A4"], "accent": "standard American"}
}
```

- `caption`: the text the audio model gets. Use genre, instruments, production and mood words.
  **Never put artist or band names here.** Describe the sound instead: say "jangly clean guitars, big
  reverb snare", not a band name. Keep it to 4–12 strong descriptors.
- `exclude`: things the generator should avoid. Bare words.
- `vocal.range`: the lowest and highest notes the melody may use; arrange.py warns outside it.

## `parts`

```json
{"name": "Distorted Guitar", "role": "dist_guitar", "double": true, "pan": 0.0, "program": 30,
 "why": "Only in the chorus: the quiet-loud jump."}
```

- `name`: free, but unique. `sections[].play` refers to it.
- `role`: one of `lead_vocal`, `clean_guitar`, `acoustic_guitar`, `dist_guitar`, `bass`, `drums`, `keys`, `pad`,
  `strings`, `lead`.
  - `harmony_vocal` and `atmosphere` are added automatically.
  - `lead` is a melodic instrument (sax, trumpet, lead synth) and plays written notes only (`lines`, below).
- `double` (dist_guitar only): two takes, hard left and right, with different inversions and the right one a
  hair late. This is what makes a guitar "wall".
- `program` (GM 0–127) and `pan` (-1..1) have sensible defaults per role.
- `why`: one sentence on what the part does for the song. It goes into the MIDI and DAW track notes.
  Write it; it forces each part to have a job.

## `sections`

```json
{"name": "Verse 1", "bars": 8, "chords": "D | A | Bm | G | D | A | G | A", "energy": 0.45, "role": "verse",
 "melody": ["@-0.5 i:A3:0.5 FOLD:D4:1.5 the:D4:0.5 MORN-:F#4:1.5 ing:E4:0.5 IN-:D4:1.5 to:E4:0.5 BOATS:A4:1.5", "..."],
 "play": {"Clean Guitar": "arpeggio", "Bass": "roots", "Drums": "rim", "Piano": {"style": "pad", "vel": 44}},
 "lines": {"Sax": "@4 F#5:1 A5:1 G5:2 F#5:2 r:2"},
 "harmony": false,
 "cue": "hushed, close"}
```

| key | meaning |
|---|---|
| `name` | unique. Use names like `Verse 1`, `Chorus 2`, `Bridge`, `Outro`: they become the lyric tags the generator sees |
| `bars` | length in bars |
| `chords` | one chord per bar, separated by `\|`. `%` repeats the previous chord. Fewer chords than bars repeat cyclically. `N.C.` = no chord. Symbols: see `scripts/score/theory.py` (e.g. `Am7`, `C/G`, `F#m7b5`, `Bbmaj7`, `E7#9`, `Gsus4`) |
| `energy` | 0–1. Sets default velocities, and later the loudness arc that the mix checks |
| `role` | `intro`, `verse`, `prechorus`, `chorus`, `bridge`, `solo`, `interlude`, `outro`, `coda`... (free text, used in reports) |
| `melody` | the sung lines (below) |
| `play` | part name → style (string) or `{"style", "vel", "vel_to", ...}`. Parts not named are silent in this section |
| `lines` | part name → written notes, for `lead` parts (riffs, solos, themes): `PITCH:beats` tokens, `r:beats` rests, optional leading `@offset` |
| `harmony` | `true` = the harmony vocal sings in this section |
| `cue` | 1–3 words for the lyric tag, e.g. `[Verse 1 - hushed]` |
| `manner` | optional, 0–1: how the voice is sung here, 0 = close, almost talking, 1 = open, sung out (default by role: verse .08, pre-chorus .45, chorus .9, bridge .55, outro .1) |
| `subsections` | optional list of `{"name", "bars", "energy", "play"}` splitting a long section (e.g. a coda in four stages); their `play` overrides the section's |

### Melody lines

Each line is a string of `syllable:PITCH:beats` tokens:

- **Stress is spelled in capitals.** `FOLD`, `MORN-`, `BOATS` are stressed; `the`, `ing`, `to` are not.
  Write an unstressed pronoun as `i`.
- A trailing `-` means the word continues on the next note: `MORN- ing`, `GRO- cer- y`.
- `-:1` or `r:1` is a rest of 1 beat.
- `@x` at the start places the line `x` beats after the section's first beat. `@-0.5` is a half-beat pickup in
  the previous bar. Without `@`, a line starts on the next bar line after the previous line ends.
- Beats are the meter's beat unit (quarters in 4/4, 3/4; eighths in 6/8).

arrange.py checks every line. The report goes to `reports/prosody.md`, and the warnings are printed:

1. **The highest note of the line is on a stressed syllable.**
2. **The longest note is on a stressed syllable.**
3. Stressed syllables land on the meter's pulses.
4. Long notes that are not chord tones are listed. They are fine as colour; check them by ear.

A melody that fails 1 or 2 sounds wrong to native listeners even when every note is "in key". Fix the
melody, not the words: move the peak, lengthen the stressed note, or add a pickup.

### Styles per role

| role | styles |
|---|---|
| drums | `none`, `hats`, `rim` (cross-stick), `groove`, `driving`, `half` (half-time), `ride`, `toms`, `build` (snare-roll crescendo) |
| bass | `none`, `hold`, `roots`, `pulse`, `eighths`, `root_fifth` |
| clean / acoustic guitar | `none`, `arpeggio`, `slow_arpeggio`, `strum`, `hold` |
| dist_guitar | `none`, `wall`, `chug` (palm-muted 8ths), `hold`, `power` |
| keys | `none`, `pad`, `block`, `comp`, `arpeggio`, `low`, `pulse`, `line` |
| pad, strings | `none`, `pad`, `swell`, `pulse`, `line` |

Options inside a style object:
- All styles: `vel` and `vel_to` (a ramp across the section).
- Guitars and keys: `octave`.
- Drums:
  - `fill_last`: a fill in the last bar. On by default for grooves.
  - `crash_first`: a crash on bar 1. On by default for loud grooves.
  - `crash_every`: a crash every N bars.

The patterns are starting points. A real arrangement mixes them, e.g. `rim` in verse 1 and `groove` from the
middle of verse 2. Split a section with `subsections` to change patterns mid-section.

## `vocal` (optional)

```json
"vocal": {"tts_voice": null, "user_voice": {"reference": "/path/to/my_voice.wav", "consent": "my own voice"}}
```

- `tts_voice`: the macOS voice that speaks the guide words. `null` picks the first real en_US speaking voice
  (`say -v '?'`, novelty voices skipped). The guide only teaches the words and pitches; the sung vocal is generated afterwards.
- `user_voice`: only for the user's **own** voice, recorded by them. Give a reference recording (30 s – 6 min
  of speech or singing): an absolute path, a path relative to the work folder, or a list of files. `consent` must say so in words. Never set this to anyone else's voice.

## What arrange.py writes (read by every later stage)

- `score/form.json`: bars, sections, subsections, chords per bar, markers (format: `scripts/common.py`).
- `score/tracks.json`: every note of every part, each part with its `role` (format: `scripts/common.py`).
  Vocal events carry their syllable, spelled as in the spec.
- `score/lyrics.json`:
  ```json
  {"sections": [{"name", "tag", "lines": [{"text", "start_beat", "end_beat", "start_s", "end_s",
                 "syllables": [{"syl", "beat", "dur", "midi", "stressed"}]}]}]}
  ```
  `text` is lower case, with hyphens joined into words. Use it for generator lyrics and for checking which
  words are heard.
- `score/score.mid`: type-1 MIDI with tempo, meter, markers, chord text and lyrics.
- `score/melody_sheet.md`: for a human singer.
- `score/lyrics.lrc`: timed lyrics.
- `reports/prosody.json` and `.md`.
