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

### Dull, no top end: fix the source first

A band can sound unclear without any build-up: it simply has nothing up top. One AI band take had 99.5% of its
energy below 6.6 kHz, and 8–12 kHz 16 dB under 1–2 kHz. The master EQ then lifted mostly noise.

- **Where it came from:** the AI band copies the tone of the demo it covers, and the demo was dull
  (`references/ace-step.md`). The fix with the biggest effect is at the source: `render_demo.py --bright`,
  rendered with the base model. Try it on one chunk and let the person listen first: it is a new performance.
- **At mix level** (no re-render), rig `clarity` (`references/rig.md`):
  - `air`: real harmonics above 9 kHz, made from the 2.5–6 kHz range, only on a band that lacks them;
  - `drum_attack_db`: the start of each hit up, after the drum peak shave;
  - `kick_duck_db`: the bass steps aside on each kick;
  - `mono_low_hz`: a tight, centred low end.
  On that take, at air 0.5, drum attack 4.5 dB, kick duck 3 dB and mono below 140 Hz (the defaults are
  gentler: attack 2 dB, mono below 120 Hz), together with a second cut in the voice's 500–1000 Hz box, these
  moved the master's rolloff
  from 12.3 to 15.2 kHz and its 12–16 kHz from -14.3 to -11.7 dB, and its 500–1000 Hz hump from +5.9 to
  +3.6 dB over 1–2 kHz. Chords heard did not change.
- **The limiter pays for drum attack.** Each dB of attack makes the master limiter work harder (on a test
  chorus: 2 dB of attack, limiter p95 1.8 -> 3.1 dB). Check `limiter p95` per section after raising it.
- **What it cannot do:** make a dull performance sound like a bright one. Generated air is a layer on top;
  the person may hear it as hiss on some parts. Turn `air.mix` down if so.

### The master flattens the soft-loud

- A bus glue compressor at -20 dB / 1.8:1 compressed almost the whole song. The verse-to-chorus jump was 8 LU
  in the mix and 5 LU after mastering.
- At -14 dB / 1.5:1 (compressing only the loudest moments) with a -15 LUFS target, the jump survived. The
  limiter also worked less in the choruses: its 95th-percentile gain reduction fell from 1.9 to 1.5 dB.
- That is why the default rig glue is gentle.

### Sections without a voice sink in the vocal version

- The master sets one loudness for the whole song. A loud lead raises every sung section, so the solo, the intro
  and the interlude end up lower than in the instrumental version, sometimes quieter than a quiet verse.
- Compare `sections_lufs` of the two versions. Lift the unsung sections in the **vocal version only**, with ramps
  at the bar lines, until each sits where the written arc puts it.
- **End every lift.** A lift drawn for a late climax and never switched off also raises the outro, and a voice
  that is set relative to the band rises with it: the whispered last line comes out louder than the verses.
- Raise the featured instrument more than its backing, and check its lead over the backing at 1–4 kHz.

### A later chorus with less bass than the first

- Generated bands do this: the last chorus is the loudest but has the thinnest low end. Compare 40–160 Hz against
  the section's loudness, chorus by chorus, and against the demo, which is even.
- First look for the missing bass: a separator can put it in another stem (a low sax or a pad). Move it back
  before adding anything.
- Then add the written bass line quietly under the real one, low-passed around 145 Hz, until the later choruses
  match the demo's growth. More than that turns to mud.
- **Fixes stack.** A repaired stem, a sampled layer and a fader ride were each right alone and too much together.
  Measure 130–250 Hz again with everything in.

### "Why can I not hear the guitars any more?" (`scripts/check/part_audible.py`)

Nobody had touched the guitars. The singer had changed: an octave higher, 1.5 dB louder, with all of the energy at 300–900 Hz, where the wall lives.
Three helpers made it worse: a rider that lifted the voice over the band whenever the band got loud, a duck of 3 dB and a cut of 3 dB in the
middle while it sang. And on one speaker the two sides of the wall cancelled another 4 dB. So after every change of the voice, measure the parts
it shares its range with:

| voice over the wall, chorus | missed by the listener | after |
|---|---|---|
| headphones | 7.5 LU | 3.4 LU |
| one speaker (left + right added) | 11 LU | 6 LU |
| ear bands covered by the voice | 23–26 % | 17–19 % |

What brought it back, in this order: limit the rider (at most +1.5 dB, not +5), halve the ducking, 3–4 dB more wall, less of it
at the sides and more in the middle, the cuts made for the OLD voice taken out and one small one made for the new (-3 dB around 600 Hz), the voice 1 dB down.
Then check three things: each chorus still bigger than the last, the climax still the peak (raise its wall too, or it shrinks by comparison), a
melody on top of the wall still on top.

### Cymbals (`scripts/check/cymbals.py`)

An AI band's cymbals can ring at a handful of fixed frequencies in every hit. Loud guitars hide it. In a sparse solo the same crash is "abnormally
sharp". `--fix` takes the whistles down, `--calm` gives single hits a natural decay. Look at the quiet sections first: four crashes of a solo had been as
loud as those of the final chorus.

### Making room for a much bigger guitar wall

Turning the guitars up does not make a chorus louder: the master holds one loudness for the song, so the verses go
down instead, and a voice that is set relative to the band rides up with it. Size comes from width, body and steps
(`references/arrangement.md`, the layered wall). To keep everything else alive under it:

- **Body on the sides, the voice in the middle.** Cut the wall's *middle* channel by about 3 dB around 2 kHz and
  2 dB around 350 Hz, leave its sides flat, and cut everything below 100 Hz.
- **The snare needs a hole.** Duck the wall 2-3 dB on each snare, in two bands only (140-300 Hz and 1.5-6 kHz):
  a few ms ahead, 50 ms long, about 100 ms back. A big reverb on the drums costs the voice more than the wall does.
- **A melody above the wall needs its own notes, not a band.** For a violin or a lead line, dip the wall at the pitch
  of each written note and an octave above it (6-9 dB, cross-faded over 50 ms or more), so the hole moves with
  the tune. Then check every note against everything else at its own pitch: a median hides the one that drowns.
- **If a top note never spoke, have it played.** A generated string section sometimes skips the highest note of the tune.
  Let the AI play the melody alone (`perform_part.py`), tune it to the section, and tuck it 5-8 dB under; louder than
  the section on any note and it steps out as a soloist.
- **Turn the old distorted stem down or keep only its top** where the new wall plays. Two walls are mud.
- **The last chord should ring, not stop**, but under whatever comes next: measure it against the first quiet note.
- **Where the singer breathes, let the wall step forward** 3-4 dB, back before the next word.

### A generated drummer has holes

Listen to the drum stem alone and read it beat by beat against the written part. What turns up, and can be repaired
with the stem's own material:

- **A fill that stops halfway**: copy the same beats from a bar where it was played, cut about 10 ms ahead of
  the beat, 5 ms joints. Use a different donor for each repair.
  Look at the last 50 ms of the piece you copy: the next downbeat often starts early, and its cut-off front turns into a
  stutter before the real one.
- **Crashes that bloom a tenth of a second late** (separation eats their front): lay the first 0.2 s of a good
  crash, above 3.5 kHz, on the downbeat.
- **Stray single hits in a passage with no drums written**: silence the stem there.
- **A verse with random hits or none**: use the groove of the other verse if the chords and the tempo are the same.
- **Two or three peaks that make the limiter push the whole band down**: soft-clip the drum stem there. The climax
  gets louder by doing less.

### Is it a fault, or is it written that way?

Before repairing a flat section or a missing build, measure the same thing in the demo. If the demo is just as
flat, it is a choice in the score: offer the change as an option instead of calling it a defect.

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
- **A box that stays at 500–1000 Hz:** after the 450 Hz cut, a converted lead still had 500–1000 Hz 8 dB over
  its own 1–2 kHz. A second, narrower cut (`cut2_db` -6 at 650 Hz) took it under 5 dB. It costs about 1 LU of
  vocal loudness; give that back with `vox_db`. Measure the lead stem first: an AI lead that was not converted
  had no box there at all (+0.3 dB), and needs no second cut.
- **The 's' cap:** the last de-esser turns the 's' band down by at most `deess_last_max_db` (8). When lowering
  its threshold changes nothing, that cap is being hit: raise it to 12–14.

### "The voice sounds blended into the band": putting it in front

Measure first: `python scripts/check/vocal_front.py <work> --mix vocal`. One rock mix the person called
"blended in" measured:
- the voice only **+1.7 LU** over the band;
- louder than the band inside 1–4 kHz only **45%** of the singing time;
- reverb plus echo only **7.7 dB under** the dry voice.

Turning the voice up is not the fix: level makes a voice louder, not closer. What placed it in front
(`rig.json "vocal" -> "front"`, `scripts/mix/front.py`):

| tool | setting | what it does |
|---|---|---|
| reverb + echo | 15–18 dB under the dry voice, 90 ms pre-delay | Words dry and close; the space comes after them |
| reverb duck | -5 dB while the voice sings | It blooms between phrases |
| centre carve | -3.5 dB in the melodic parts' mid channel, 1–4 kHz, while the voice sings | The voice is in the centre; this opens exactly that spot, and the band keeps its width |
| rider | keeps the voice about +2.5 dB over the band inside 1–4 kHz, phrase by phrase | Lifts up to 5 dB, cuts at most 1.5 |
| parallel compression + soft saturation | 25% | Quiet syllables come up; the voice gets denser and closer. In loud choruses check that syllables still differ (below) |
| last de-esser | ratio-driven | Everything above raises the "s" sounds; this de-esser must come **last** |

Results:
- the voice went to **+4.7 LU** over the band;
- louder than the band in 1–4 kHz **74%** of the time;
- the reverb ended up 17.7 dB under the dry voice;
- the "s" sounds were softer than before;
- the words heard in the mix stayed the same or improved.

Traps found on the way:
- **A rider measuring over a wide band** (300 Hz–5 kHz) turned the voice *down* by 2.5 dB: the voice's own
  low-mids made it look loud enough. Measure in 1–4 kHz.
- **+6 LU and more over the band sounds like karaoke,** and it drops an instrumental climax below the sung
  choruses. Aim for about +4 to +5.
- **Without the last de-esser,** the loudest "s" came within 2 dB of the voice body, which is harsh.
- **Compression that suits the verse flattens the chorus.** The same thresholds that hold a soft verse press a chorus voice flat:
  the median 50 ms level inside notes sat 1.3 dB under the loud level, against 5 dB in the dry take, and that reads as
  mechanical. Send loud sections into the compressors about 6 dB lower (the section level is matched afterwards).
- **When the voice gets louder, so do its low-mids.** Cut the box a little more (e.g. -7 → -10 dB at 450 Hz).

### Keep the climax the loudest point

- A vocal on top of the last chorus can make it louder than the instrumental climax that follows.
- Lift the late sections of the band in the vocal mix (about +3–4 dB) so the climax stays the loudest moment.
  Check `sections_lufs` in the vocal mix's loudness report.

### Harmony

About 6 dB under the lead, slightly off-centre, into the same reverb and echo. If words get lost (about 2 words
in one measured case), lower it to 8 dB under.

### Doubles: a wider chorus without a louder voice

`mix_vocal.py --doubles L.wav R.wav` puts two other takes of the lead far left and far right (rig `vocal.doubles`):
- 11 dB under the lead in the choruses, 9 dB in the last one, none in the verses: the difference is what opens the chorus;
- low-passed at 5 kHz, so the lead alone carries the consonants and two more "s" never arrive late;
- brought to the lead's level inside each section first. A quieter take would vanish otherwise, and "9 dB under" would
  mean something else in every section;
- on a stem of their own (`12 Vocal Doubles`), and into the same reverb and echo.

They must be different takes (`references/vocals.md`). If the lead's words get harder to follow, lower them by 2 dB before
touching the lead.

### Echo throws

One word at the end of a line sent into a louder quarter-note echo answers in the gap after it, and leaves every other
word dry. List them in rig `vocal.throws`: `"7"` (the last word of lyric line 7), `"7:stay"`, or `[t0, t1]` in seconds. Two or
three in a song are an event; one on every line is just an echo.

### A pickup or a single word that is much too loud or too quiet

A section with less than a second or so of voice in it cannot be metered: the loudness of one short word says nothing about
the section, and the level set from it is wrong by many dB. `mix_vocal.py` gives such a stretch no level of its own: a pickup
takes the gain of the section it leads into, and a word that spills over keeps the gain it had. Do the same with anything
set per section: delivery and doubles go by lyric line, so the first word of a chorus sung before the bar line already
belongs to the chorus.

## Loudness and delivery

- Streaming services normalise to about -14 LUFS (Apple Music to -16).
- -14 LUFS is the safe default. -15 keeps more soft-loud contrast and plays about 1 dB quieter on Spotify than
  -14 masters, with no difference on Apple Music.
- True peak at or below -1 dBTP.
- **The limiter has to see the peaks between samples.** One that only reads the samples must run with a much lower
  ceiling to pass -1 dBTP, and presses every loud section by that much more (2 dB or more on dense rock). The
  master limiter here is true-peak aware; `limiter p95` in the loud sections should stay around 1 dB.
- **Stems can peak above full scale** although the master does not, and a 24-bit file cuts those peaks off. The
  mixers write such a stem as 32-bit float.
- WAV 24-bit/48 kHz masters, and a 320 kbps MP3 for listening.
- Peak-to-loudness ratio: rock masters around 9–12 dB are normal. 14+ dB is very dynamic, which is fine if
  chosen on purpose.
