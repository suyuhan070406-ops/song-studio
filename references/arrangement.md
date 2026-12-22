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
- **Palm-muted 8ths (`chug`)** build tension before a chorus. A sustained `hold` is for the last bar before a
  drop.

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

## Arranging for a generator

The AI band covers the demo, so the demo must already sound like the arrangement:
- Loud roles (drums, bass, distorted guitars) at band level in the demo, colour parts 5–8 dB under. The
  generator copies the balance.
- If the generator keeps ignoring a part, the part is too quiet or too unusual for the caption. Name the
  instrument in `style.caption`, or add it back from the score in the mix.
- Keep each chunk musically complete (whole sections). Cuts mid-phrase come back as audible seams.
