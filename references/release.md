# Releasing: where a song stands, and what moves it up

## The honest ladder

| level | what it sounds like | what it takes |
|---|---|---|
| Bedroom demo | the idea is clear; sounds like MIDI or a phone memo | score demo, rough vocal |
| **Polished demo** | a full band sound, a convincing arc, clean specs, but a synthetic performance | this pipeline, carefully done |
| Independent release | real performances, a mix judged by ears | the person (or a singer) sings; real players replace at least the lead instrument and guitars; someone mixes by ear |
| Major-label release | the above at the top of the craft | studio, session players, a mix engineer, a mastering engineer |

**Where this pipeline gets you:** a polished demo with release-grade technical specs. In scored reviews, the
writing, arrangement and mastering specs came out near independent-release level. Performance and vocal came
out well below it.

### What moves a song up, in order of payoff

1. **A real lead vocal.** It fixes timbre, performance and intelligibility in one step.
2. **A vocal mix done by ear.** Set the boxiness, consonants, air and level per section by listening
   (references/mixing.md lists the starting points).
3. **Real guitars or the lead instrument.** The AI band is one stereo render split by a separator, so every
   stem carries bleed and masking artefacts. A re-mix has little room.
4. **Groove.** A generated band keeps near-perfect time (beat deviations around 7 ms). Some genres live on a
   drummer's push and pull.
5. **Songwriting gaps.** Hook density, a signature riff that returns, a last chorus that lifts
   (references/songwriting.md).

When the person asks "is it releasable?", answer in two parts:
- **technically:** the specs below;
- **musically:** where it is on the ladder, and the next step.

## Technical specs (any distributor)

- Master WAV, 24-bit (or 16-bit), 44.1 or 48 kHz, stereo.
- Integrated loudness about -14 LUFS (-15 for very dynamic material). True peak at or below -1 dBTP.
- No clipping, no silence longer than a couple of seconds at either end, clean fades.
- Metadata: title, artist, writers, ISRC (the distributor issues it), explicit-lyrics flag, language.
- Artwork: at least 3000×3000 px, no text that is not the title or artist.

## AI content and rights

- **Disclosure:** many distributors and platforms now ask whether AI generated parts of a track (vocals,
  instruments, lyrics). Answer truthfully and say which parts.
- **Licences:** check the terms of every generator used.
  - Free plans of hosted generators often forbid commercial use.
  - Local open models have their own licences.
  - Soundfonts and sample libraries have licences too.
- **Voices:** only the person's own voice, with their consent. Never a real artist's voice or name.
- **Lyrics and melodies must be original.** Never reuse lines from songs the person shows as references.

## The package

`scripts/release/package.py` writes one folder per version:
- the masters (vocal and instrumental) at the top;
- stems of each mix, the pre-master mix;
- the DAW project (DAWproject: Studio One 6.5+, Bitwig, Cubase 14), which includes the score MIDI;
- the rig (every knob), the measurements, the melody sheet and timed lyrics;
- a README: what changed since the last version, the numbers with their noise, and what to listen for.

Hand the person the folder and the two or three things they should check by ear.
