# Measurements: what each check means, its noise, and its limits

You cannot hear the song. These checks catch objective failures: wrong chords, a buried vocal, a flattened
arc. They cannot tell whether it is good. Every report to the person should end by naming what they should
listen for.

| check | script | what it says | good / noise / ceiling |
|---|---|---|---|
| Prosody | `score/arrange.py` -> `reports/prosody.md` | highest and longest note of each line on a stressed syllable; stressed syllables on pulses | every sung line passes |
| Chords heard | `check/chords.py` | fraction of bars whose written chord is heard (chroma vs chord templates) | Ceiling = the same detector on the score demo (often 60–70% for jazz-coloured harmony, lower in solos). A take far below the demo has drifted |
| Mud / clarity | `check/mud.py`, `check/clarity.py` | per section: octave balance, stems crowding each other, drums' lead over the band, limiter work | Compare versions. Moves under about 0.4 dB are noise |
| Top end of the band | `render_demo.py` (prints it), `loudness_report.json` -> `clarity.air.band_top_end_db` | 8–12 kHz against 1–2 kHz, dB | A dull AI band take about -16; a classic demo about -17; a bright demo about -6; a bright band take about -4. Air is added below -10 |
| Section loudness | `loudness_report.json` (mix stage) | LUFS per section, soft-to-loud jumps in LU, climax vs everything else | Rock: verse to chorus about 5–8 LU; the climax loudest |
| Master specs | `loudness_report.json` | integrated LUFS, true peak, limiter reduction | -14 (or -15) LUFS, at most -1 dBTP |
| Vocal take | `vocal/metrics.py` -> `vocal/pick.json` | pitch within 50 c of the notes, note coverage, extra singing, words on time, words recognised | Good AI takes: 89–96% / 77–95% / 70–82% |
| Words in the mix | `check/intelligibility.py` | Whisper on the finished mix vs on the vocal alone, per chunk | On a full song (200+ words) about ±3 points is noise: the same audio measured twice differed by 2.6. On a short song (about 50 words), near-identical mixes scored anywhere from 49% to 71%, so don't decide anything on it there. Whisper hallucinates repeated phrases at the end of chunks; read the transcript |
| Vocal vs band per octave | `loudness_report.json` of the vocal mix | vocal minus band in each octave, per section | Boxy if low mids are 10 dB+ over the band; dull if 12–16 kHz is far under it |
| Voice in front | `check/vocal_front.py` | per section, where the voice sings: voice minus band (LU); share of time louder than the band in 1–4 kHz; median margin there; band centre share; reverb vs dry; voice loudness spread | Blended: about +1–2 LU and under 50%. In front: +4–5 LU and 70%+. Karaoke: +6 LU and up. Reverb about 15–18 dB under the dry voice |
| Pitch of the lead | `vocal/tune.py --report-only` | each note's centre vs the written pitch; notes within 10/20/35 cents; notes far off, with times | AI and converted leads: about 70–80% within 10 c before correction, 85–95% after |
| Speaker similarity | `vocal/convert_voice.py` -> `voice_report.json` | the converted voice vs the person's recordings (0–1) | Their own two recordings score about 0.90 against each other; zero-shot conversion about 0.68–0.70 |
| Range | `check/range.py` | the middle of the melody against the middle of the person's speech, semitones, per section | 0-9 natural, 9-14 high, over 14 out of reach: move the melody first, nothing later repairs it |
| Can a part be heard | `check/part_audible.py --part NAME` | voice over that part in stereo and on one speaker, share of ear bands the part wins, share the voice covers | A wall of guitars was missed at 7.5 LU (11 on one speaker) and back at 3.4 (6). Compare versions, there is no pass mark |
| Cymbals | `check/cymbals.py` | how far a cymbal whistles over its surroundings, whether it decays | 9–14 dB is normal, 20 and more whistles; falls under 8 dB in 0.45 s = held flat |
| Slips | `check/slips.py` | on a voice alone: voice after the end of a line, a last word that slides off its note, a bend inside a held note or a word an octave off, a word heard twice, growl at half the pitch, clicks | Growl under 5 % of a line is clean, 10 % and more is another take. A recogniser can repeat itself: listen before cutting a "twice" |
| Manner of the singer | `check/manner.py` | on a voice alone, per section: brightness, vibrato, sung share, how long notes end; share of note changes slid into, when and how fast a new pitch is reached | Verse and chorus "sung the same way": 11 cents of vibrato in both, chorus +3 dB only from the vowels. Two manners: at least two of ring +2.5 dB, bright +4 dB, full +6 dB, vibrato +5 cents, share +12 %, stronger note ends. Slid into: 68 % was heard as odd, about 20 % is natural. `full` (fundamental against the second partial) and `edge` (2–4 kHz against the fundamental): only between takes of the same section; about 2 dB less `full` on most lines was heard as a squeezed throat |
| Height of the singer | `check/height.py` | on a voice alone: trembling and noise of every held note, sorted by pitch; `floor` = what the measure says about a perfectly clean synthetic voice on the same notes | 3–5 % is clean, 8 % and more was heard as hoarse. The floor must be near 0: then the measure sees the singer, not the pitch |
| Natural or synthetic | `check/natural.py` (`--reference` = against the person's own recording) | on a voice alone: breath between the harmonics, jitter, wobble and how clock-like it is, trembling (`rough`: a clean singer 4-8 %, 28 was heard as "hoarse, not human"), level movement inside notes, top end | Compare versions and the reference, there is no pass mark. Jitter: a person's recording about 7 cents, conversions about 4. Clock 1 = the same vibrato over and over. Speech has few long notes: compare only breath and top with it |
| Passes of a conversion | `vocal/convert_voice.py --passes` -> `voice_report.json` -> `lines` | which pass sings every line, its notes on pitch, lost, words heard | The chosen lines are the best of several noisy readings: judge the finished file (`chunks` in the same report), not their scores |
| Comparison | `check/compare.py` | all of the above for two versions, plus an A/B excerpt | Report the deltas, not just the new values |

## Reading the numbers honestly

- **State the noise** next to the number. "60 → 66% (±3 noise)" is honest; "60 → 61%" is no change.
- **Name what got worse,** not only what got better. Every change costs something. In past fixes:
  - brighter consonants cost harsher "s" sounds;
  - deeper vibrato cost the pitch score;
  - a harmony cost two words.
- **When a measurement contradicts itself,** trust the one closest to what people hear. If the converted
  vocal alone lost words but the finished mix gained them, the mix wins.
- **Detector ceilings are not targets.** A 38% chord score in a modal solo can be 90% of what that detector
  can see there. Measure the score demo with the same detector before calling it weak.
- **Never fake a listen.** Say "measured, not heard", and give the person a short A/B excerpt with one or two
  specific questions.
