# Working lessons (process, not music)

Things that cost hours, or the whole result, when making songs end to end with a person.

## Machine time

- **The Mac sleeps and long jobs stop silently.** A voice conversion once paused for 7 hours overnight. Run
  every long command under `caffeinate -i -s`. Scripts that wait for one another should caffeinate too.
- **Chain long jobs.** Write a small shell script that waits for job A, then runs B, C, D, and logs each step
  with the time. Start it in the background and report when it finishes. Don't make the person wait for
  each step.
- **Know the slow steps:**
  - a voice conversion takes about 30 s per second of audio, and `--passes 3` three times that;
  - band renders take a few minutes per chunk and seed;
  - Whisper checks take about a minute per mix;
  - everything else takes seconds.
- **Resumable scripts.** Re-running a stage skips what exists, so a crash or a usage limit costs one step,
  not the night.

## Agents and usage limits

- Large fan-outs of parallel agents can exhaust an account's usage limit. When the limit hits, every agent
  stops and all unsaved work is lost: one 8-agent build once spent millions of tokens re-reading a project
  and wrote nothing.
- So:
  - use 2–4 agents with exact, short file lists;
  - have each write its files as it goes;
  - keep the critical path in the main loop;
  - tell the person the rough cost before a big fan-out.

## Testing a fix

- **Then test the fixes together.** Fixes that passed alone can add up to a new fault, or cancel each other (a
  word repair made on an old file brought its clicks back). Rebuild from one chain and run every check again.
- **Let someone else try to refute the plan.** A second pass with the job of proving each finding wrong rejected
  about a third of them here, including two that would have made the mix worse.
- **Change one thing per test.** A dull band suggested two fixes: the full model, and a brighter demo. Testing
  them apart (2 seeds each, one chorus, loudness-matched) showed the model alone changed nothing and the demo
  did all of it. Testing them together would have credited the wrong one.
- **Test on one chunk before the whole song.** One chorus with 2 seeds per setting took 15–20 minutes; a
  whole song takes hours, and the person may still prefer the old performance.
- **Check that a setting really reached the tool.** A model named in a request was quietly replaced by the
  loaded one; only the server's log said so. Read back what was used (`band/chunks/*.json` -> `server_model`).
- **New defaults reach old songs.** A key missing from a song's `rig.json` is filled from the default, so a
  re-mix after a skill update can change. Note it in the song's log, and pin values when an old mix must stay.

- **Send in reviewers who don't know your conclusion.** After weeks of work on one mix, four fresh reviewers (faults, voice,
  tone, arrangement), each told only what the person wants, found in half an hour what every earlier pass had missed: a
  still electronic whistle in the band render, a held word cut off by the gate, two notes that dropped an octave
  halfway, a chorus voice compressed until every syllable was equally loud.
- **Then have each finding re-measured and the fix tried on an excerpt.** About half of the proposed fixes were too strong,
  and several did nothing a listener would hear (a bass layer under a full guitar wall, quiet sampled drums). Ask the
  verifier for the size of the change, and accept "leave it" as an answer.
- **Render the lossy step more than once.** Two conversions of the same take, only the seed changed, kept 53% and 89% of the
  words of a hard passage. One render says little about a setting: compare settings over several seeds, and choose the
  best per line for the song.
- **Hide the names for the last comparison.** Copy the old and the new version to folders called P and Q, with the same file names, and
  ask two fresh reviewers for the better one per aspect, with evidence; then a third to refute them. They confirm or deny the
  work without politeness, and their list of small faults in the winner is the most useful to-do list of the project.
- **Matching a number is not the goal the number stood for.** A rasp layer brought the noise between a voice's harmonics to the level of the
  person's own recording, and made it sound broken. When a repair adds something no performer did, let the person hear ten seconds before
  building on it.
- **When three repairs in a row each help a little, look one level up.** Tone, breath and level were treated for weeks; the cause was the key
  of the vocal line.
- **When a constraint goes, look at everything it decided.** A melody was lowered an octave so that one person's voice could sing it. Later that voice
  was dropped, but the melody stayed low, and the new singer sounded hoarse there for a whole version. Keep a list of what each decision was for.
- **When something disappears, look at what changed beside it.** "I cannot hear the guitars" had nothing to do with the guitars. The new voice hid them.
- **Two versions that measure exactly the same are the same file.** A whole round of checks once ran on a mix that still held the old voice. Equal decimals gave it away: compare
  one number that must differ before reading the others.
- **A score only sees what it was asked.** "All words heard, all notes right" cannot notice what was sung IN ADDITION. For every score, ask what fault
  would leave it unmoved, and look for that one separately: extra syllables, repeated words, half-pitch growl.
- **Test a measure on something whose answer you know.** Before trusting "the low voice is hoarser", a perfectly clean synthetic voice sang the same
  notes at both heights. It read 0.3 % and 0 %, so the 13 % was the singer. A measure that calls a clean tone hoarse only at one height would have
  sold a wrong cure.
- **A cloned voice is only as good as its reference.** Half a minute of phone speech turned a clean sung take 10 dB darker at 1–4 kHz and
  noisier, and every measurement of likeness called that an improvement. The person called it hoarse, "like a cow". Ask early whether it must be
  their voice at all. If not, keep the AI singer unconverted, give it a character in the caption (thin, nasal, reedy, plain straight notes), and
  let the person choose between three singers by ear, 45 s each in the real mix, before a whole song is built on one.
- **Ten good fixes can add up to a bad mix.** Five reviewers each proposed sound cures; stacked, the mix was too thick at 250 Hz, words jumped out that
  two fixes had lifted twice, and the de-essing ate consonants. Apply them, then have the stack measured again as a whole, by someone whose job is to
  refute, before keeping it.
- **Check once more after the last fix.** The final round of small repairs is where new damage comes from. Compare the finished file with the version before
  the last edits, only for things that got lost: that ten-minute check found two broken words and a stray backing syllable.
- **Clear and natural pull apart.** The synthetic guide's own words, sent through the voice conversion, were easier to
  understand than the sung takes and sounded less like a person: flatter, less breath. Ask which one the person wants
  before optimising a words-heard score.
- **Too little material cannot be metered.** A level, a pitch centre or a word score from under a second of voice is chance.
  Let such a stretch follow its neighbour (a pickup takes the next section's gain).

## Versions and files

- **One folder per version.** Never overwrite a delivered version. The person may prefer the older one, and
  comparisons need it.
- **Copies, never hard links.** A hard-linked "backup" changes silently when the original is edited.
- **Keep a backup of every script before changing it** (`.before-vN`), and keep them out of deliverables.
- **A log** (`<work>/log.md`): the brief, each decision with its numbers, each request in the person's own
  words. A later session, or another assistant, can continue from it.
- **Handoffs:** when the person may continue with another tool, keep a self-contained handoff folder that is
  updated automatically after every change. It holds a readme first, then the current best version, the
  lyrics and chords, the singing material, the project and stems, and the rig.

## Talking with the person

- **Say plainly that you cannot hear.** Every report gives measured numbers with their noise, what got worse,
  and the one to three things they should listen for, with an A/B excerpt.
- **Translate their words into knobs:**
  - "blurred" turned out to mean octaves fighting in late sections;
  - "AI voice" turned out to mean template vibrato and boxy tone;
  - "mechanical" turned out to mean clock-like vibrato, no breath, one tone for the whole song, every syllable equally
    loud, and a fixed whistle in the band that had nothing to do with the voice (`scripts/band/detone.py`);
  - "too hoarse, not human, just humming" turned out to mean a melody far above the person's range, and a rasp layer added to
    make the voice "more human" (`scripts/check/range.py`, `references/vocals.md`);
  - "too hairy" (a fuzz guitar) turned out to mean too much gain and too many fizzy layers, not a wall that was too big;
  - "the way it moves between notes is odd" turned out to mean that two notes in three started on the old pitch and bent into the new one,
    a fault of the guide (`scripts/check/manner.py`);
  - "verse and chorus are sung the same way" turned out to mean one guide manner for the whole song; captions and mix did not help;
  - "squeezed where the band gets loud" turned out to mean a chorus opened by pushing: a weak fundamental and too much at 2–4 kHz, put there by our own guide
    (`full` and `edge` in `scripts/check/manner.py`, `guide.py --relax`). The fix for one complaint can cause the next: compare with every earlier version,
    not only the last one;
  - "doesn't explode" turned out to mean the master flattening the arc.
  Write each one down in the log.
- **A named singer is a style reference, not a voice.** "Like that singer" becomes delivery (close, breathy, strained),
  layering (doubles, harmony) and mix (dry, far, echo). Never imitate a real singer's voice, and never put an artist's name
  into a generator prompt.
- **Respect decisions.** Once they say "keep the lyrics", stop proposing lyric changes.
- **Keep the instrumental a first-class deliverable.** People often sing over it themselves, or take it to
  another tool.
- **Their language for conversation, English (or the song's language) for the lyrics.** Explain theory in
  their terms when asked; many people want every chord and the reasoning for it.
- **Be honest about level.** "A polished demo, not yet an independent release: the vocal performance is the
  gap" is more useful than praise.
