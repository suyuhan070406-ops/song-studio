# Mixing and mastering: problems that were measured, and the fixes that worked

Every entry here started as a number that showed the problem. Measure first (`scripts/check/*`), change one
knob (`rig.json`, see `references/rig.md`), then measure again.

## The band

### "It all sounds blurred together"

Check `mud.py` per section. The causes found most often:

- **Strings sustaining in the guitar wall's register.** Move or thin them in loud sections, or carve them
  per section.
- **The drums' lead over the band shrinking in later sections.** The band grew and the drums didn't.
- **The limiter pumping.**
  - Raising the drums without shaving their peaks makes the limiter pump harder.
  - Raise drums with their transients controlled, and check the limiter's reduction per section
    (`loudness_report.json`).

A mix the person already likes can be the **tone reference** (`rig.master.tone_ref`). The master is matched to
its spectrum. Don't fight it: a sub-bass layer added on top was simply undone by the tone match.

### The master flattens the soft-loud

- A bus glue compressor at -20 dB / 1.8:1 compressed almost the whole song. The verse-to-chorus jump was 8 LU
  in the mix and 5 LU after mastering.
- At -14 dB / 1.5:1 (compressing only the loudest moments) with a -15 LUFS target, the jump survived. The
  limiter also worked less in the choruses: its 95th-percentile gain reduction fell from 1.9 to 1.5 dB.
- That is why the default rig glue is gentle.

### Arrange with the faders: automation

`rig.json "automation"` holds fader points `[bar, dB]` per stem, or `"*"` for the whole band. It is applied
after the master's own section riding, so the ride does not undo it.

- **Verse drums too loud** (louder than the clean guitar that should carry the verse): -4 dB through the
  verse, back to 0 on the last bar so the fill still pushes into the chorus.
- **A coda crescendo that doesn't grow:** draw it.
  - Drop 4 dB into the quiet start, push in stages, full at the climax, then drop for the last note.
  - One coda went from 5 LU to 11 LU between its quiet start and its climax this way.

### Effects per section

The rig switches pedals per section. Effects that suit a quiet section smear a loud one. What worked:

| part | effects | when |
|---|---|---|
| clean guitar | chorus + dotted-eighth delay + plate reverb | the delay only in quiet sections, off under the wall |
| distorted wall | a parallel second fuzz | only at the climax |
| bass | parallel drive | in loud sections |
| drums | a little transient shaping and room | |
| lead instrument | reverb, with an echo only in its solo | |
| strings | hall reverb | only in the coda |

After every effect change, check that clarity per section moved less than about 0.4 dB. Re-run the chord
check: a stacked fuzz can cost a bar or two of audible harmony.

## The vocal

### Boxy, dull, words unclear (typical of AI and converted vocals)

Measured in a chorus, vocal minus band per octave:
- +11 dB at 250–500 Hz and 500–1000 Hz;
- -3 dB at 2–4 kHz;
- -17 dB at 12–16 kHz.

So the vocal was loud and still unintelligible.

The vocal chain that fixed it (`rig.json "vocal"`):

| knob | value | what it does |
|---|---|---|
| low-mid cut | -7 dB at 450 Hz (Q 0.8) | removes the "box" |
| presence | +4.5 dB at 3 kHz | consonants |
| high shelf | +4 dB from 5 kHz | consonants |
| exciter ("air") | 0.25 | Saturates 3–7 kHz and keeps only the new harmonics above 8 kHz. EQ cannot boost what isn't there; a converted voice has almost nothing above 12 kHz |
| de-esser | after all the brightening | it has to catch what the brightening adds |
| vocal level | -1 dB | |

Results:
- Words recognised in the finished mix rose by 6–14 points per section.
- In the chorus, the vocal-minus-band gap shrank to +7/+8 dB in the low mids, -1 dB at 2–4 kHz and
  -4 dB at 12–16 kHz.

The costs:
- **Sibilance:** "s" sounds came out about 6 dB brighter. Have the person listen. If they are harsh, lower the
  5 kHz shelf to +2 dB or the air to 0.15.
- **Gain staging:** a loudness leveller after the EQ partly undid the cut: a 7 dB cut gave a 2–4 dB
  measured drop. Choose settings by the measured result, not by the knob value. Three variants rendered side
  by side are cheap.

### Keep the climax the loudest point

- A vocal on top of the last chorus can make it louder than the instrumental climax that follows.
- Lift the late sections of the band in the vocal mix (about +3–4 dB) so the climax stays the loudest moment.
  Check `sections_lufs` in the vocal mix's loudness report.

### Harmony

About 6 dB under the lead, slightly off-centre, into the same reverb and echo. If words get lost (about 2 words
in one measured case), lower it to 8 dB under.

## Loudness and delivery

- Streaming services normalise to about -14 LUFS (Apple Music to -16).
- -14 LUFS is the safe default. -15 keeps more soft-loud contrast and plays about 1 dB quieter on Spotify than
  -14 masters, with no difference on Apple Music.
- True peak at or below -1 dBTP.
- WAV 24-bit/48 kHz masters, and a 320 kbps MP3 for listening.
- Peak-to-loudness ratio: rock masters around 9–12 dB are normal. 14+ dB is very dynamic, which is fine if
  chosen on purpose.
