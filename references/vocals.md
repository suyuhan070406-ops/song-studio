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
- A style reference ("sing it like that band") is for the delivery, the layering and the mix: close or far, breathy or
  rough, doubled or alone, how much echo. Never for the voice: nothing here imitates a real singer. Translate the
  reference into such words, and say so to the person.
- A common wish is "the voice just must not sound AI; judge the music". Work on the music, and on the
  vocal only until it stops sounding machine-made.

## First: does the melody fit the voice? (`scripts/check/range.py`)

Ask for half a minute of the person's normal speech before the melody is final, and run `range.py`. Speech sits near the bottom of
a voice; singing up to about an octave above it sounds like that person. Further up there is nothing to copy: a converter
paints a low voice onto high notes, and the result has weak fundamentals, hollow vowels and words nobody can tell apart.

This was the most expensive mistake on record. A full song had its melody 15-20 semitones above the person's speech. A week of repairs
(body, odd partials, breath, grit, equalisers, louder faders) each measured a little better, and the person's verdict was
"too hoarse, not a human voice at all, and in the choruses it is just humming". The same melody one octave lower, sung
and converted again, in the same evening:

| | an octave too high | in the person's range |
|---|---|---|
| likeness to the person's recording (their own two recordings: 0.85) | 0.67 | 0.89 |
| words a recogniser caught in the first chorus, whole mix, big guitar wall | 30 % | 93 % |

So when a voice "doesn't sound human", check in this order: **range, then the sung take, then any layer added on top, and only then
the mix.** Write `vocal.range` in `song.json` from what `range.py` prints. To move a finished song: lower the lead's octave numbers in
`song.json`, run from `score` to `guide`, and sing again; chords and band stay.

## An AI singer has a comfortable height too (`scripts/check/height.py`)

The section above is about a voice that must be somebody's. When the AI singer's own voice is the final one, the question turns round: at
which height does THIS singer sound clean? On one song the melody had been put an octave down for a converted voice. The AI singer kept that
height after the conversion was dropped, and its listener said "very human now, but too hoarse, and higher please". Measured note by note:

| height of the note | loudness trembling, melody an octave down | same melody at the written height |
|---|---|---|
| Ab2–B2 | 12.9 % | – |
| C3–Eb3 | 8.3 % | – |
| E3–G3 | 5.4 % | – |
| Ab3–B3 | 4.9 % | 3.1 % |
| C4–Eb5 | 3.6 % | 3.2–3.8 % |

- **Sing one verse and one chorus at two or three heights before the whole song**, run `height.py`, and send the person 45 s of each in the real mix.
  A few semitones barely helped the verse there; the octave did, and the person chose it.
- **Asking in the caption for a "steady, supported, firmly voiced" tone changed nothing.** Height did, and so did freedom: in two of the
  sections, takes sung with `--noise 0.1` trembled 4–7 %, takes with 0.15–0.2 8–13 %. Elsewhere it made no difference. Sing a rough section
  again at 0.1 before trying anything else.
- **An octave leaves the band alone. A few semitones do not**: every pitched stem has to move too, the drums stay. Use the streaming shifter
  (`pedalboard.Pedalboard([PitchShift(n)])`, a constant 5 ms early at 48 kHz: pad 240 samples in front). The offline
  `pedalboard.time_stretch(..., pitch_shift_in_semitones=n)` wandered by up to 0.13 s along a song, which smears the attacks against the drums.
- **A higher singer is brighter and feels louder.** Take back the presence and shelf boosts made for the low voice, add a little at 450 Hz, and pull the
  verses back until the first chorus opens as far as before.
- **The old low harmony may now be the right one.** A harmony sung for the low lead lay a sixth under the high one: clean, and out of its way. Keep it
  quiet: at -12 dB it cost one line its words in a loud chorus, at -15 dB it did not. Listen to, or transcribe, each line with and without it.

## The chain

```
TTS words -> WORLD pitch to the notes (guide) -> expressive gestures -> ACE-Step sings over the band
  -> Demucs separates the vocal -> scored, best take per chunk (or per line: comp) -> gated to the notes
  -> (pitch plan checked against the score, loosened -> Seed-VC, several passes: own timbre)
  -> harmony from the lead -> vocal chain, doubles, echo throws + mix
```

Every arrow loses a little. Keep the chain as short as the deliverable allows.

## The guide (`scripts/vocal/guide.py`)

- macOS text-to-speech speaks each word with a standard-accent English voice. Pick by accent, not by the
  person's accent: "learn my timbre, not my pronunciation" is a common request.
- WORLD (pyworld) replaces the pitch with the written note.
- **Each lyric line is sung through** (`scripts/vocal/legato.py`). The vowels of every word are found from the sound, only they are
  stretched, and each is held until just before the next consonant. Consonants keep a speaker's length. One pitch line runs
  through the whole lyric line and the line gives up a little time at its end for a breath.
- **Notes change inside the consonants, so every vowel starts on its own note.** One chosen word per open line slides on purpose.
- **Every section has its manner** (`--manner`, or `"manner": 0..1` on a section in `song.json`): 0 = close, almost talking, 1 = open,
  sung out. By default verses are close, choruses open, a bridge in between.

- Measure it before using it: the guide should have 98–100% of its pitch within 50 cents of the notes.

### A voice that keeps breaking off

"There are gaps in the middle" is usually the guide's fault, not the singer's. When each spoken word is stretched as a whole, its closing
s, v or t is stretched too: 0.2–0.5 s of near silence in the middle of a line written without a rest. The AI singer copies the hole
exactly, and no mix or edit fills it. In one song the chorus lines had 0.6–1.4 s of such holes each; with a sung-through guide the same
singer, seed and settings left 0–0.4 s, all of it real consonants, words heard went from 91 to 100 %, and the new note was reached 55 ms
after the beat instead of 90. So look at the level inside each line first, compare it with the guide's, and repair the guide.

`--slide 0.7` is crisper, `1.4` lazier. `--by-word` is the older guide.

### "The way it moves between the notes is odd"

Look at where the change sits, not at how smooth it is. A guide that centres every change on the beat, over 0.13–0.25 s, lets each vowel begin
half an interval away and bend into place. The singer copies that exactly. In one finished lead 68 % of the note changes were slid into that
way (guide 80 %), even after a silent t or k, where a change should not be heard at all; the listener called it odd after having praised everything
else. With the changes moved into the consonants the guide fell to 9 % and the sung takes to about 20 %.

- A change of 1–2 semitones that takes 150 ms is a slide to the ear (threshold about 0.16 / T² semitones per second); 50–80 ms is not.
- A person never does it twice alike: vary length and shape by about 25 %, scoop into some lines only, let some line ends fall.
- Dips on repeated notes and little counter-movements in the guide come back three times as deep. Leave them out.
- `scripts/check/manner.py` counts it (`slid %`): under about a third is fine.

### "Verse and chorus are sung the same way"

Volume, equaliser, reverb and doubles do not make a second manner; the singer has to sing differently. **With the singer following the guide
closely (cover strength 1.0) the guide decides, not the caption**: captions that asked for a relaxed verse and a wide-open chorus over the
same guide gave the same mouth size, the same slope of the spectrum and no vibrato in both. What a guide hands over almost one to one: the size of
the mouth, the brightness of the voice, vibrato, note length and swell. What it does not hand over: breath noise.

| | close (verse) | open (chorus) |
|---|---|---|
| spectrum | a little softer above 1 kHz | full fundamental, open 1–2 kHz, air above 5 kHz; **not** much more at 2–4 kHz |
| first resonance | as spoken | hardly higher (see "The chorus sounds squeezed") |
| long notes | die away, no vibrato | start firmly, hold, bloom late, vibrato 20–30 cents after about 45 % of the note |
| line ends | let go early, some fall | held, a quick breath |
| timing | a little behind the beat, looser | on the beat |
| weak syllables | clearly weaker | nearly level |

Keep both inside the voice the person already likes: no smaller mouth in the chorus (it sounds squeezed), no added breath or rasp in the verse (it
sounds hoarse). Then keep the difference through the edit: match the tone of a line only to its own section, give vibrato to the choruses only, put
less room on the verse and more on the chorus. Do not try to make a chorus out of a verse with filters afterwards: the noise comes up with it.
`scripts/check/manner.py` compares the sections; run it on the first verse and the first chorus before the rest is sung.

### "The chorus sounds squeezed" (pinched, throaty, "relax!")

A chorus can be opened in two ways. Pushing (first resonance up 8 %, 2–4 dB more at 1.5–5 kHz, big swells) is bright and different from the verse, and
listeners soon hear a squeezed throat. Loosening gives it size through a full fundamental. The measure that agreed with one listener over three versions was
**the fundamental against the second partial, on the same words and notes** (`full` in `scripts/check/manner.py`): in both versions called squeezed
it was lower on most chorus lines (three in four or more), by about 2 dB on average, than in the one that was not; `edge` (the strongest partial at 2–4 kHz
against the fundamental) helps to find the worst notes. One listener, so take it as a direction, not a limit. Compare it only between takes of the same
section, because notes and vowels move it more than the throat does.

- `guide.py --relax` (0 pushed .. 1 loose, default 0.4) sets it in the guide; the singer follows almost one to one. Check one take before singing many.
- Do not overshoot: at 1 the chorus is as dark as the verse, and "sung the same way" is back. Keep the difference in held notes, late vibrato, fullness and
  room; give back 1–2 kHz and the air above 5 kHz with a gentle EQ (about 2 dB), and leave 2.5–4 kHz alone.
- A loose voice gives up consonants as well: lift only the unvoiced parts by 2–3 dB, and test the words **in the full mix**, against the wall, with several
  windows. A line that was fine alone can vanish there; another take of the line helps more than volume.
- High "ee" vowels stay pinched longest. If one partial at 2–2.6 kHz carries the note, notch just that one.
- Compare with every version the person has heard, not only the last one: a fix for "verse and chorus are the same" can bring the squeeze back.
- A single line that is still tight can get 2–4 dB more fundamental with a filter that follows the pitch. That is a repair, not a replacement for singing it again.

Which take for which manner: how much freedom the singer gets (`--noise`) does not suit every section alike. In one song the low, quiet verse
and the bridge were clean at 0.1 and hoarse from 0.2 on, while the choruses and the other verse had every note right only at 0.2–0.25. Try both on
one take each before singing many seeds.

When a listener says "odd", draw the pitch curve over the written notes and look at it before trusting any score. The slid notes had passed
every check on the median pitch of a note for several versions.

### After comping an unconverted singer: what to check

- **Give each section's take only its own time.** Section takes start early and end late, so their windows overlap. Pasted one over the other, the
  tail of one take cut the first word of the next section in two. Cut every candidate at the section border, 0.1 s before the next first word.
- **A held vowel can look like an "s"** to an automatic hiss reducer when it is bright and quiet: 0.4 s of a last line went silent. Never touch an event
  whose level at 150–900 Hz is within about 11 dB of the vowels around it.
- **Listen for half-pitch creak** (energy halfway between the partials). Another take of the same line is nearly always clean; no repair is as good.
- **Even out the tone from line to line** above 4 kHz (up to 6 dB) when lines come from different takes, then match the whole to the sample the
  person chose.
- **Held notes too straight?** `scripts/vocal/drift.py`. Straight is a style, ruler-straight reads as tuned.
- **Doubles:** use other takes only where they sing the same words and notes. Where none does, a copy of the lead 17–24 ms later with its own drift is
  better than a hole on one side. Set their level per line, from the untouched signal, with borders that do not overlap.

### Why the guide needs to be expressive

The AI singer copies the guide's pitch movement. With a guide whose vibrato is one fixed 5.5 Hz template,
the finished vocal's fine pitch movement measured almost identical to the guide (12–13 vs 10–12 cents).
No phrase sounded like the singer chose to push it. That is a large part of what people hear as "AI".

The guide therefore varies each note (the full list belongs to the `--by-word` guide; the sung-through one stays almost straight, `--vibrato` for more):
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

**Sing it alone: `--solo`.** The guide alone is the source and the caption asks for one singer in a dry room. No band to be separated
from, so no watery residue, and clearer words: 81-96 % heard in the very first solo takes, where the best lines of many
takes over the band reached 78 %. A 40 s chorus takes one to two minutes. `--noise 0.1` is freer and clearer with a wrong note now and then,
`--noise 0.25` has every note right: sing both, then comp.

**The caption is a singing instruction.** "Raspy", "cracked", "slurred", "half whispered" were obeyed, and cost the lyrics. Ask for a clean,
relaxed voice and clear words. If the person wants an edge, let it come from the take, not from a layer afterwards.

Over the band (without `--solo`):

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

### "He sounds as if he were squeezing his throat"

The words of the caption are obeyed. "Light, high, youthful, slightly nasal" on a guide with a mouth made 16 % smaller gave exactly that, and at a
high pitch it reads as a pinched voice. What opened it, at the same height: the guide's mouth at its natural size (`legato.py --formant 1.0`; 0.96 for more
chest) and a caption that asks for "a relaxed, open throat, round open vowels, full chest resonance, easy and unforced", with nothing about nose, lightness or
age. The singer follows the guide: resonances came out 9–11 % lower on the same notes. Too open turns dark and hollow, so let the person choose from two
sizes in the real mix. Then bring the harmony and doubles along: an old harmony with the old small mouth behind the new lead sounds like a second person.

**A word attacked twice on a long note** ("just-just", "keep, keep"): nine takes at `--noise 0.1` all did it on one word, and every splice of them sounded
odd. A take at 0.25 held it on the beat, and that verse was the best one altogether. When all takes share a fault, change the setting, not the seed.

**Repairs that need no new take**
- *A stuttered or doubled syllable*: copy the same syllable from another chorus, whole bars away, and slide it by up to 3 ms so that the waves match at the
  joins. Correlation 0.93 aligned, -0.24 unaligned: the same edit, once inaudible and once a bump.
- *Growl*: hold back the partials at 0.5, 1.5, 2.5 times the pitch, following it, only where they come within 26 dB of the real ones. Growl fell from
  5–12 % to under 3 % of the frames in all lines but one.
- *A line that is heard as an ugly other word*: try each take's version **inside the band**. Alone, most of eight were clear, in the mix two.

## What the scores cannot see (`scripts/check/slips.py`)

A comp with every word heard and 97 % of its notes right went to three reviewers. They found five things that stop a listener, and
none of the scores had moved. After the repairs three fresh reviewers found two more. All of them:

| slip | where it hid | repair |
|---|---|---|
| half a syllable sung after the last word of a line, on another note (twice) | after the line, where nothing is scored | fade the held note, mute to the next breath, **before** the reverb |
| a word sung twice ("keep, keep"), the next one squeezed | the word score only asks whether the written words are there | the same words and notes from another chorus (here one exact copy, whole bars away, level matched line to line), or another take |
| a crack down an octave at the start of a long word, 0.2 s | too short to move the note's median | as above |
| a held last word that slides off to another note | on the pitch scores the note itself is right | fade it out before the slide |
| a hump or dip of a semitone in the middle of a held word | the middle of the note is right | another take, or take the measured bend away by varispeed, back in time at the end (a phase vocoder whose shift moves leaves small ticks) |
| a syllable sung twice inside a word ("jack-et-et") | words and notes are all there | mute the second one and sing the first a little longer. The syllable from another take often makes a different word of it: transcribe after every such joint |
| a word an octave up | a pitch tracker with a ceiling of 700 Hz reports the right note | another take: search up to 1100 Hz |
| a click of one millisecond in a gap between two lines | nothing measures gaps | mute 10 ms |
| a growl through one quiet line: the voice splits at half its pitch | the trembling measures look at 20–90 Hz and miss it | another take of the line |

Run `slips.py` on every song-aligned take before choosing, not only on the finished lead: among eight takes of a line one was usually free of all of it.
Lines with the same words and notes in two choruses are spare parts for each other.

**Better than the best patchwork is a whole section from one take.** A comp of the best lines from four takes needed nine repairs and kept its seams.
Three to four more seeds per section, two minutes each, brought a chorus with every word and every note right in one piece, and a second one that was nearly so;
two single words were replaced in a whole verse. One person singing a section through also sounds more like one person. Sing more before you cut more.

## When the vocal sounds mechanical

"Make it natural, I don't need every word" is a clear order of priorities: hearing a person comes first, words second.
What people hear as a machine measured as six things, and each has its tool:

| what it is | tool | measured |
|---|---|---|
| vibrato like a clock, pitch held too still | `convert_voice.py --loose 1` | wobble inside held notes 17 -> 7 cents on a full song; the curve moves about 15 cents (std), so it stays in tune |
| one unlucky conversion of a line | `convert_voice.py --passes 3` or more | one hard passage: 53% of the words heard in one pass, 89% in another |
| hollow, pipe-like low and middle notes, some sounding an octave high | `body.py` | notes with their odd partials 14 dB or more under the even ones: 20% of one register before, none after; 12 hollow notes on a second song, none after |
| a low voice pushed up an octave and more | `check/range.py`, then move the melody | see the first section: nothing else on this list comes close |
| an AI singer kept at the very bottom of its range: hoarse, rumbling | `check/height.py`, then sing higher | trembling of the lowest notes 12.9 -> 3.1 % |
| one bare voice in a big chorus | `mix_vocal.py --doubles` | two other takes, 9–11 dB under the lead |
| every chorus note equally loud | gentler compression in loud sections (`references/mixing.md`) | level spread between the notes of a chorus line 0.5 -> 2.4 dB |

`run.py <work> --solo --loose 1 --passes 3 --doubles --body` does all but the first and the last. Then measure with `check/natural.py`, and let the
person compare one verse and one chorus with the version before.

**Sung takes before the guide's own words.** The guide itself can be sent through the conversion. Its words come out
clearer than the AI singer's, but the singing is flatter and has less breath: nobody ever sang it. When naturalness
matters, convert sung takes, and use the guide only for a line that no take sings.

**A second, freer round of singing.** The first takes still carry the guide's fine pitch movement. Sing again over the
best sung comp instead of the guide, and let the model leave it:
`sing.py <work> --over vocal/lead_comp.wav --strength 0.6 --noise 0.15`. Then comp again over all takes. The new round was not
better line for line: about a third of the final lines came from it. The gain is the wider choice.

**Choose lines by how human they are, not only by words heard.** Between two lines that are both in tune, prefer the one
with less of the guide's pitch movement, more level difference between its notes, and more breath in a quiet section.
Check the finished comp note by note: a line chosen for its feel can carry one note an octave off or swallowed. Take only that
word from another pass (15 ms crossfades), not the whole line.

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
- **A freer curve:** `--loose 0..1` (off by default; about 1.0 when the vocal sounds mechanical). The converter copies the
  curve exactly, the guide's vibrato included. Loosening scales the vibrato inside held notes down, keeps the scoops and
  falls, and adds a slow drift, a small offset per note and a fine unevenness. The harmony moves with the lead.
  - `pitch_plan.py <work> --loose 1` shows the numbers in seconds, before anything is converted.
  - `tune.py` afterwards pulls the notes back onto the score. `run.py` gives it `--keep-cents 20` then; or skip it.
- **Several passes:** `--passes N` converts the take with N seeds and keeps the best pass of every line, scored by notes on
  pitch, lost notes and, with less weight, words heard. The lines are joined like a comp.
  - Passes differ a lot, mostly on hard lines. Three is a good start; every pass costs a full conversion, and the
    finished ones are kept.
  - The choice is in `vocal/voice_passes.json`. After listening, change a line's `pass` and run the same command again: it
    is only joined again. `"keep": true` protects a line from `--choose`. `voice_report.json` lists the pass of every line.
  - `--doubles` (3 passes or more) also writes `vocal/double_L.wav` and `double_R.wav` from the passes the lead does not
    use. `--source other.wav --out vocal/double_L.wav` converts a different sung take instead, which moves in time as well.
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
followed at Rubber Band's 21 ms update rate. If the vibrato is too deep, loosen the curve before the conversion
(`--loose`), or make a calmer guide and re-sing.

**Before you call a short note flat, look at its curve.** A quick note sung with a slide from below spends half its length under the
pitch, so its median reads a semitone low although the vowel arrives. Only a vowel that never arrives is wrong. If it is a passing
note, bend that vowel alone (play it 3-5 % faster for its 100 ms and cross back in the closure of the next consonant).

**Clicks.** Every finished vocal file is checked for lone clicks (a jump under 0.35 ms with nothing else around it: a
splice, a converter's glitch). They are rebuilt from the 10 ms on either side, and the times are printed and written into
the step's report. The burst of a "t" or a "k" is wider and stays.

## Harmony (`scripts/vocal/harmony.py`)

- The harmony is made from the lead itself: WORLD moves each note to the written harmony pitch and keeps the
  spectral envelope. It is the same voice, never a chipmunk, and it changes notes where the singer does.
- It follows the lead's vibrato. A deep-vibrato lead gives a harmony with less time "on" the exact pitch
  while the median error stays small (about 4 cents). That is fine.
- Mix it about 6 dB under the lead, slightly off-centre. If it costs intelligibility, lower it to about 8 dB
  under.

## Consonants: what a conversion swallows (`scripts/vocal/consonants.py`)

A converter rebuilds the vowels and loses the air. In measured conversions s, t, k, sh and f came back 10-25 dB weaker than they were sung, and
with them went part of the words. They are noise from the mouth and carry next to no timbre, so `consonants.py` puts the sung take's own ones back,
at the moments it sang them, above 3.2 kHz, 3 dB under the take. Run it straight after the conversion, before tuning (same timing needed).
A synthetic top end (an exciter) is not a replacement: it follows the vowels.

The same script gives the syllables their loudness back (`--syllables`, on by default): a converter makes some words sink and others jump. Draw fader
rides only after this step.

**Then tame the hiss.** The restored "s" sits at 4-4.5 kHz, and every presence boost lifts it: in one mix it was as loud as the vowels. The rig's
`front.deess_low` handles it. Do not overdo it: 10 dB down cost consonants the words needed, 5-7 dB was right.
An "s" held for half a second or more is a take's mistake, not a style: keep about a quarter of a second of it. Keep its END when it opens the next
syllable (sh-ining, st-op), its BEGINNING when it closes a word (pas-s), and look 0.2 s ahead for the vowel: in "stop" the t sits between. An
automatic cut that missed this swallowed the t and half the vowel, and only a check of every edit against the uncut version found it.

System voices stop near 6 kHz, and the AI singer copies the dull "s" of the guide. `sing.py --solo` therefore gives the guide's consonants a top
first; the takes came back with "s" sounds 10-20 dB stronger at 8-11 kHz.

## Body: the chest of a converted voice (`scripts/vocal/body.py`, optional)

A conversion learns the timbre mostly from speech and then sings an octave or more above it. What it gets wrong is always the
same: the fundamental of low and middle notes is too weak, the 2nd partial too strong, with a hump at 450-750 Hz.
- **Measure first:** `body.py <work> --measure` prints the voice's tone per section role next to the target (the middle between the
  sung take before the conversion and the person's recording), and counts the hollow notes.
- Without `--measure` it writes `vocal/lead_body.wav`: one smooth curve per section role below 1.2 kHz, then the odd partials of the
  notes that lost them. Tune, harmony, delivery and mix come after it.
- **A box cut in the mix takes the fundamentals away again.** 8 dB at 450 Hz made a voice less boxy and left the fundamentals
  of the verse 7 dB under the 2nd partial. After the first mix run `body.py` once more with `--stem` on the lead stem of that
  mix, or make the cut smaller and higher (around 650 Hz).
- An equaliser cannot raise a partial that isn't there. That is what the note repair is for.
- Reviewers who did not know which version was which picked the repaired voice without hesitation: 46 thin notes against 3, about 10 s
  of singing that read an octave high against 1 s.
- Run it on the doubles too. Hollow doubles are masked while they are quiet and come out when they are raised.

## Delivery: breath and grit (`scripts/vocal/delivery.py`, not recommended)

**Tried on a finished song, and the person hated it.** "Too hoarse. Not a human voice at all." The numbers had looked right (as much
noise between the harmonics as in their own recording), but the layer trembles 15-90 times a second, and that is what a damaged voice
does. In 0.9-4 kHz the trembling went from 6 % to 28 % (`natural.py`, "rough"; a clean singer 4-8), and the words heard in
the solo voice fell from 72 % to 58 %. A solo vocal hid it; the mix, which cuts the low mids, brought it out. Grit is therefore off
unless `--grit` is given. What the tool does, for the record:


A layer under the finished lead. The voice itself is not touched, so words, pitch and timbre stay.
- **Breath:** a whisper made from the voice's own mouth shapes, with noise instead of vocal cords, above 1.8 kHz. "s"
  sounds are left out. Default: 3 dB under the voice's own sound up there in verses, 1 dB in an outro, 2 dB in choruses,
  where the noise beats with the vocal cords (`pulse`) so that it melts into the pressed tone.
- **Grit:** what a soft saturation adds to the voice, below 3.5 kHz, trembling at random. The rig's values (0.26 in choruses, 0.32 in
  the last one, a trace in a bridge) count only with `--grit 1`; the default is 0.
- **Rasp is noise, not harmonics.** Plain saturation made a chorus buzzier: the gaps between the harmonics at 4-7.5 kHz
  stayed 24 dB deep. Pulsed breath plus trembling grit brought them to 13 dB; the person's own recording had 6.
- Rules per section are in `rig.json` (`vocal.delivery`, see `references/rig.md`). `--breath 3` or `--grit 0.5` shifts the whole
  song for an A/B.
- It writes `vocal/lead_styled.wav`: mix that file. Make the harmony before this step, from the plain lead.
- Too much breath raises hiss and "s" sounds in the mix, because the vocal chain brightens it again. Listen for that
  first.

## Doubles

- Two more takes of the lead, one on each side, only where the song opens up (`mix_vocal.py --doubles L.wav R.wav`).
- **A double is another take, never a copy.** A copy of the lead, delayed or detuned, makes the voice hollow. The mixer
  compares the waves line by line, leaves copied lines out, and stops when a file is mostly a copy.
- A double that is as exactly in tune as the lead adds level, not width. A few cents of slow drift (8-10 cents, slower than once a
  second) makes it a second singer.
- Best first: the person sings the line twice more; other sung takes, converted; the unused passes of one take
  (`convert_voice.py --doubles`: same timing as the lead, so use `--loose 1` with it).

## Replacing single lines in a finished vocal

New words or one bad line do not need a new vocal: sing and convert only those lines (whole phrases, with the neighbours as context),
splice at the quietest point, and then check what usually goes wrong:
- the new lead file has another overall level than the old one: bring it back to the old level before the mix, or every setting that was
  balanced against it (harmony, doubles, sends) shifts;
- weak pickups ("i", "and") come out of a conversion 10-20 dB down: raise them by hand to about 10 dB under the line, or take that word
  from another pass;
- the harmony and the doubles still sing the old words.

**When no new take sings the line in time,** build it from performances you already have. The conversion takes the words from the audio
and the pitch from the curve, so the two may come from different places: words from wherever the singer sang them well (the same words in
another chorus, moved and stretched word by word to their written times), the pitch movement from the approved performance of the old
line, if the notes are the same. Unvoiced sounds need pitch 0 in the curve. Both come out as one voice, and it is all real singing.

**Check a new line in time, not only in tune.** A median pitch per note passes a word that arrives a beat late or breaks in the middle.
For every written note look at when its pitch arrives, how much of the note is on it, and the longest hole inside it; and look at the
lead, the harmony and the doubles side by side, because they have to say the same syllable at the same moment.

## In the mix

See references/mixing.md. The converted voice tends to sound boxy and dull: too much 250–1000 Hz, too little
2–4 kHz, and nothing above 12 kHz. The vocal chain in rig.json fixes most of it.
