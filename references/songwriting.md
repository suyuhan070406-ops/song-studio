# Songwriting: words, melody, harmony, form

These are the problems that came up again and again when making full songs with a person. Each rule
exists because breaking it was heard, or measured, in a finished song.

## Lyrics

- **Concrete things, plain statements.** Use objects, actions, places and numbers:
  - "I kept your coffee cup a week", not "I can't let go of you".
  - One image per line. Never explain the metaphor; the listener gets it.
- **No circling.** If two lines say the same thing in different words, cut one. Lines that circle, or sound
  affected, are the first complaint about AI-written lyrics.
- **No theory words.** Use the idea as the skeleton, never as vocabulary. A song built on a philosophical
  idea should not contain its jargon.
- **A true detail anchors a metaphor.** A real fact (a date, a number, a place) makes the image feel found,
  not invented.
- **Ask what the song must not be** (e.g. "not a love song", "no politics") and keep to it.
- **The title line returns.** The chorus should repeat its hook: the title, or the line people will
  remember. Two or three times per chorus is normal in rock and pop.
- **Freeze the words before the vocal is generated.** Every changed word after that means re-singing that
  section and re-converting the voice, which takes hours of machine time. Offer changes once, record the
  person's decision in the log, and do not re-propose them.
- Never copy lines from lyrics the person shows you. Learn the craft from them.

## Prosody: where the words sit in the melody

In English, stress is meaning. A melody that puts the wrong syllable on the high or long note sounds
foreign even when every note is in key. arrange.py checks every line; write the melody so it passes:

1. **The highest note of each line is on a stressed syllable.** "to-MOR-row", never "to-mor-ROW".
2. **The longest note of each line is on a stressed syllable.**
3. **Stressed syllables land on the meter's pulses.** In 3/4 the main one is beat 1; in 4/4, beats 1 and 3.
4. **Lines that start with a weak word get a pickup.** "and then the..." starts before the bar line, so the
   stressed word lands on the downbeat.
5. **Don't start every line on beat 1.** Template phrasing makes a melody sound generated. Mix:
   - pickups;
   - lines that start after the downbeat;
   - a bridge with its own rhythm (floating, longer notes, or busier).
6. **Function words are short and low.** Articles, prepositions and pronouns take short notes, usually in
   passing.

### A second look at finished lyrics

When the song is recorded and the words may still change, touch few lines and keep the note count:
- **Sing the last note of every line in your head.** A weak last syllable ("memo-RY") on the longest note of the song is a fault that nobody
  names, they only find the line awkward. Put a stressed word with an open or round vowel there.
- **Check the facts.** A line that states a number will be looked up by somebody.
- **Stock images and famous titles** slip in while drafting. Replace them with something from the song's own world: a place from verse 1 that
  returns in verse 2 is worth more than any new image.
- Changed words need new takes only for those lines, but **the harmony and the doubles sing them too**.

## Melody

- **Range:** the verse sits low and narrow, the chorus higher. The highest note of the song belongs in the
  last chorus or the climax, on its most important word.
- **The hook:** a short melodic shape on the title words, repeated exactly. Reviewers mark songs down for
  "no hook density" more than for anything else.
- **A signature riff or theme.** An instrumental phrase in the intro that comes back: after a chorus, under
  the bridge, at the end. A theme that is played once and never returns is a missed hook.
- **Long notes on chord tones.** Non-chord tones are colour (a 9th over a major chord is lovely), but a held
  non-chord tone should be a choice. arrange.py lists them so you can check by ear.
- **Solos are melodies.** Write motifs that develop (repeat, sequence, climb). A solo written as scale runs
  reads as an exercise.

## Harmony

- Modal colour (Dorian, Mixolydian, Lydian) gives a "not quite major, not quite minor" feel without exotic
  chords.
- Chromatic third relations (e.g. C to Ab) give a lift that a listener feels even without knowing why. Save
  them for the chorus or the climax.
- **Generators simplify chords.** An AI band follows triads and 7ths well. It often loses complex
  extensions and slash chords, so keep the defining colour in the written part. The chord check measures
  what survives.
- Every chord symbol in the spec must be one theory.py understands; arrange.py rejects the rest.

## Form and arc

- **One emotional arc** per song: quiet → loud → quieter → biggest → release.
- **Soft-loud is the strongest device in rock.** The verse really quiet (few parts, cross-stick or hats,
  clean guitar), the chorus really loud (wall of guitars, full kit, bass 8ths). It has to survive the
  mastering, which tends to flatten it; see references/mixing.md.
- **The last chorus must be bigger than the others.** Add a harmony vocal, more parts, a higher register,
  or a key lift. A final chorus that only repeats is a common review complaint.
- **A long coda** works as a slow crescendo in stages (quiet theme → build → full band → climax → fade), each
  stage 4–8 bars, the climax the loudest point of the song. Make the stages explicit with `subsections`.
- **Long songs (5 min +):** offer a radio edit (cut a verse, shorten the coda) as a second deliverable.

## Working with the person

- Show the words and structure before any audio, and ask.
- Explain choices in their terms. Say "the chorus moves through a major-third shift, which is what gives
  the lift", not a theory lecture. Many people want the chord names and the reasoning for every step: give
  them, plainly.
- Their taste words ("muddy", "robotic", "cheesy") are precise once translated. Keep a list in the
  log of what each one turned out to mean for this person.
