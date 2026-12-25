# Arrangement: who plays what, when

## Every part has a job

- Write one sentence per part (`"why"` in song.json) saying what it does for the song. If you can't, the
  part is probably clutter.
- The sentence goes into the MIDI and DAW track notes. Whoever opens the project later (a person, a real
  band, another assistant) learns the intent, not just the notes.

## Soft-loud and the energy arc

- The arc is set by **which parts play**, not by the fader:
  - a quiet verse has few parts;
  - a loud chorus adds the wall (distorted guitars doubled left/right), the full kit and bass 8ths.
- `energy` (0–1) per section drives default velocities and is the target the mix checks against. Write the
  arc you want: verse 0.3–0.5, chorus 0.8–0.9, final chorus or climax 1.0, outro low.
- Verse 2 can grow halfway: split it with `subsections` and add a part or a busier groove in the second
  half.
- Measured in finished mixes: the chorus should end up about 5–8 LU louder than its verse in a dynamic rock
  song. If the master flattens it, fix the master (`references/mixing.md`), not the arrangement.

## Don't stack parts in the same register

Mud is two parts competing in the same octave at the same time. In a measured "it all sounds blurred
together" mix, three things caused most of it:
- **Strings sustaining in the same register as a guitar wall.** Move them up an octave, thin them in loud
  sections, or give them their own section.
- **Drums losing their lead over the band in late sections.** The band got louder and the drums did not.
- **Limiter pumping.** Raising the drums without shaving their peaks makes the limiter pump harder.
  `scripts/check/mud.py` reports these per section.

The rule of thumb: in each section, give each octave band one owner.

## Drums

- Fills mark section changes. A fill in the last bar of a section (`fill_last`) and a crash on the first
  bar of the next is the clearest signal a listener gets that something new starts.
- Quiet sections: hats, cross-stick (`rim`), or ride. Loud sections: `groove` or `driving`.
  Builds: `toms`, then `build` (a snare roll crescendo) into the climax.
- In 3/4 rock (a rock waltz), the snare on beats 2 and 3 (the 2 lighter) keeps it from sounding like a
  ballroom waltz.

## Guitars

- **Clean guitar:** arpeggios on real guitar grips (open strings ringing) carry quiet sections. In loud
  sections, keep it under the wall: it carries the chord colour (the 7ths and 9ths) that the distortion
  smears.
- **Distorted wall:** two takes, hard left and right. Use different inversions (low strings on the left, high
  strings on the right) and the right a hair late, so they don't fuse into one guitar. Full chords, not bare
  power chords, so chord changes stay audible.
- **When the wall is what the song lives on, build it in layers** instead of taking it from the band render
  (next section).
- **Palm-muted 8ths (`chug`)** build tension before a chorus. A sustained `hold` is for the last bar before a
  drop.

## A wall of guitars, built in layers

`python scripts/band/guitar_wall.py <work> --sections "Chorus 1,Chorus 2,Final Chorus"` writes the parts, has the
AI play each one alone, puts each through its own amp and stacks them. What makes it work:

- **Split the chord over two amps.** A low part (root, fifth, octave) and a colour part (the two notes that name the
  chord, usually 3rd and 7th). Two notes a fourth or a fifth apart stay clear through any amount of fuzz; a
  four-note maj7 through one fuzz turns to mush. Built this way a wall can be several dB louder and its chords
  *easier* to hear than before.
- **Voice-lead the colour part** like a melody that hardly moves, and check it against the note the singer holds.
  A 7th in the guitar a semitone from a long sung root rubs; play the root there and let the 7th come in later.
- **Keep the low chord thick on every root.** From A2 up, put the fifth under the root (E-A-E instead of
  A-E-A), or that chord is thinner than its neighbours.
- **Left and right are different guitars**: their own written source, timing, pickup, pedal and speaker. Two takes of
  one source are nearly the same performance; their body adds up in the middle, on top of the voice and the bass.
  Measure the left/right correlation at 120-500 Hz: 0.7 is one guitar, near 0 is a wall.
- **Less gain than you think.** Size comes from the number of simple parts, not from the pedal. A wall its listener called "too hairy"
  was fixed at the same loudness by 10 dB less gain into the first stage, 6 dB less into the second, and by rolling off the layers that came
  out of the generator's own fuzz amp above 2.9 kHz: 3-10 kHz fell by 5.5 dB, and how noise-like 2-6 kHz is went from 0.30 to 0.17
  (`reports/guitar_wall.json`). The consonants of the voice live in the same place, so the words gain too.
- **Make a ladder.** Every loud section is bigger than the last one, by a layer or by 1-1.5 dB, and grows once more
  halfway through. Three choruses with the same wall sound like one chorus played three times.
- **Shrink before you grow.** If the guitars already peak in the bars before the big entrance, the entrance gets
  smaller, not bigger. Thin them, narrow them, take 2-3 dB out, or stop everything for a beat.
- **Leave out more than you add.** No extra guitars under a solo, no feedback note where another part holds one,
  nothing ringing over a line that should stand alone.

## Keys, pads, strings

- Keys and pads belong in the quiet places, quartal or close voicings, mid register. In a loud section
  they mostly add mud.
- Strings:
  - **pads** under choruses;
  - a **swell** (velocity rising over the section) for builds;
  - a **line** (the top voice moving slowly) for a counter-melody;
  - a slow, staged string crescendo is a strong ending.
- Generated bands often drop quiet colour parts entirely, so check after the band render. The mix stage can
  play such a part back from the score (`score_layers` in rig.json). Keep it quiet, about 13–15 LU under the
  band, so it adds colour without sounding pasted on.

## Lead instruments (sax, trumpet, lead synth)

- Written notes only (`lines`).
- A theme in the intro that **comes back** later.
- An answer phrase between vocal sections.
- A solo built from motifs.
- Over a rock groove, a modal solo works best on a static or slowly moving harmony.

## When the band is finished and the song still sounds the same twice

"Add an instrument, change an effect" is a request for contrast, not for more. The order that worked:
1. **Chart it first.** Per four bars: which parts sound, how loud, which bands are empty, how wide. Usual finds: verse 2 is verse 1,
   chorus 2 is chorus 1, the solo has nobody under it, a written bass line that the band never played.
2. **Ask from three sides, then cut.** Three independent arrangers (or three passes with different hats: the era's producer, the
   texture person, the jazz or chamber arranger), four to seven ideas each with exact notes; then one critic who merges and throws out more than
   half. Rule: at most two new things per section.
3. **One signature.** A four-note cell on one sound that nothing else uses, that changes with the harmony (one note a half step lower on
   the chord from outside the key) and comes back in the first and last bars. Say it rarely: nine times was too many in review.
4. **Moves that cost no notes** are often the strongest: one long flanger sweep over a building section (`jet` pedal), one beat of silence before
   the last chorus, a held note that stays while the chords move, a chord printed through its reverb and turned round before an entry.
5. **Protect the favourite passage.** A new line under the owner's favourite moment must stay under it in the band where that instrument
   sings (compare 0.8-2 kHz, not the overall level). A part can be 8 dB down on paper and still take that instrument's place.
6. Every new part is its own stem with its own switch, so any of them can be taken out in a minute.
7. **Check the instrumental on its own.** Its sections are often trimmed differently from the vocal version, so a new part set to "x dB in the
   finished mix" comes out too loud there. Compare every stem between the two versions, section by section: new parts must move
   with the band. A stop that works around a held word is a dropout without the word: leave some room sound in it.

Part checks that caught real faults: a part that pans somewhere else than the instrument it continues; one of two doubled guitars 25 ms
early; a pure tone held for 20 s (give it overtones and a swell); a tuned percussion note against strings that sit 15 cents high.

## Arranging for a generator

The AI band covers the demo, so the demo must already sound like the arrangement:
- Loud roles (drums, bass, distorted guitars) at band level in the demo, colour parts 5–8 dB under. The
  generator copies the balance.
- If the generator keeps ignoring a part, the part is too quiet or too unusual for the caption. Name the
  instrument in `style.caption`, or add it back from the score in the mix.
- Keep each chunk musically complete (whole sections). Cuts mid-phrase come back as audible seams.
