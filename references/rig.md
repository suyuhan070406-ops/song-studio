# The rig: every mixing and mastering knob

The rig is the mixing desk of one song: a JSON file, `<work>/rig.json`. The first run of `master_band.py`
copies `rig/default_rig.json` there; from then on you edit the song's copy and re-run. The band performance,
the chords and the timing never change, only the sound, so each try costs a minute, not a new render.

```bash
python scripts/mix/master_band.py <work>                      # stems/ -> mix/instrumental/
python scripts/mix/mix_vocal.py <work>                        # + vocal -> mix/vocal/
python scripts/mix/mix_vocal.py <work> --name vocal_b --set presence_db=3.5   # one knob, a second version
python scripts/check/compare.py <work> vocal vocal_b          # numbers + an A/B excerpt to listen to
```

Change one thing at a time, then compare. Both mixes are mastered to the same loudness, so the A/B is fair.

## How the file is read

- **Missing keys come from the default**, so an old `rig.json` keeps working when the default grows.
  The stem tables (`gains_db`, `pedals`, `eq`, `width_db`, `automation`, `score_layers`, `section_rides`)
  are taken whole from the song's file, so deleting a pedal there really removes it.
- **Keys that start with `_`** (`"_why"`) are notes. Write down why you turned a knob; the next person (or you,
  next month) needs the reason more than the number.
- **Stem keys**: a stem is looked up by its file name (`"02 Distorted Guitars"`), then by the name without the
  number (`"Distorted Guitars"`), then by each of its roles (`"role:dist_guitar"`), then `"*"`. The first
  match wins. Roles come from the stem groups in `song.json` (default: `DEFAULT_STEMS` in `scripts/common.py`).
  The default rig uses only `role:` keys, so it fits any song.
- **Sections are chosen by rule, not by name** (`"when"`), using the role and energy written in `song.json`:

| `when` key | selects the sections where |
|---|---|
| `roles` / `not_roles` | the section's role is / is not in the list (a subsection also counts as its parent's role) |
| `energy_min` / `energy_max` | the written energy (0-1) is at least / at most this |
| `loudest: k` / `quietest: k` | the section is among the k highest / lowest energies |
| `from_frac` / `until_frac` | the section starts at or after / before this fraction of the song (0.5 = the second half) |
| `last_of_role: true` | it is the last section of its role (the last chorus) |
| `names` | explicit section names (only in a song's own rig) |

All keys must hold. No `when` = every section. A pedal can also take `"sections": ["Bridge", ...]` (names) and
`"on": false` (bypassed). Switching is smoothed over one bar, like a player stepping on a footswitch.

## Tempo: delay times and modulation rates from the BPM

A real player sets delays and tremolos to the song's tempo. The scripts do this from `score/form.json`; for a
pedal by hand:

- quarter note (ms) = 60000 / BPM. If the BPM counts eighths (6/8 or 12/8 written as eighths per minute),
  quarter = 120000 / BPM.
- eighth = quarter / 2; dotted eighth = quarter x 0.75; eighth triplet = quarter / 3; sixteenth = quarter / 4;
  dotted quarter = quarter x 1.5.
- a rate in Hz for a note value = 1000 / (its length in ms). Tremolo in eighths at 120 BPM = 1000 / 250 = 4 Hz.
- slow modulation (chorus, phaser) that breathes with the song: one cycle per bar = BPM / (60 x beats per bar)
  Hz; one per two bars is half that.

| at 120 BPM (4/4) | ms | Hz |
|---|---|---|
| quarter | 500 | 2.0 |
| dotted eighth | 375 | 2.67 |
| eighth | 250 | 4.0 |
| eighth triplet | 167 | 6.0 |
| sixteenth | 125 | 8.0 |
| one bar | 2000 | 0.5 |

Note values in the rig: `"1/4"`, `"1/8"`, `"1/8."` (dotted), `"1/8t"` (triplet), `"1/16"`, `"1/2"`, or a number in seconds.

Knob positions on real pedals are given as clock positions: noon is half way.

## Signal flow

**Instrumental (`master_band.py`)**, per stem: `gains_db` -> score layer (added) -> `pedals` -> drum bus
compressor (`drums`) -> clarity `eq` -> `width_db` -> drum-keyed duck (`duck_on_drum_hits`) -> `carve` ->
drum peak shave -> `clarity` (air, drum attack, kick duck, mono lows). Then for the whole band: `arc` ride ->
`tone` ride or `master.tone_ref` match -> `automation` and `section_rides` -> `master`.

**Vocal (`mix_vocal.py`)**: lead (and harmony) -> high-pass -> box cut -> low-mid cut -> second cut ->
presence -> 5 kHz shelf -> 10 kHz shelf -> exciter -> de-esser -> two compressors -> `front.density` (lead
only) -> level per section + phrase leveller -> `front` rider -> `doubles` (same chain, set against the lead) -> last
de-esser -> sends (plate, echo, `throws`); the band
dips for the words (and opens its centre, `front.ms_carve_db`); climax rule; the same `master`.

Two rules behind the order:
- **Pedals change character, not level.** Each stem's chain is loudness-matched to its input. Level belongs
  to `gains_db`, `section_rides` and `automation`.
- **Hand-drawn moves come last.** The arc ride and the tone ride steer toward a target; anything drawn before
  them is pulled back.

## `gains_db`

Static level per stem in dB, e.g. `{"role:drums": -1.5, "08 Atmosphere": 3}`. Up: that stem is louder all
song. Use it for the overall balance; use rides and automation for changes over time.

## `pedals`

Per stem, an ordered list, like a pedalboard into an amp.

| pedal | knob | range | turn it up | turn it down | a real player |
|---|---|---|---|---|---|
| `fuzz` | `drive_db` | 0-30 | dirtier, more compressed, longer sustain | cleaner | fuzz "sustain" knob; 2 o'clock is a classic wall |
| | `mix` | 0-1 | more of the added fuzz | closer to what was played | a blend knob, or a second amp |
| | `tone_hz` | 2000-8000 | brighter, more bite | darker, thicker | "tone" knob; 11 o'clock is thick |
| | `mid_db` at `mid_hz` | -6 to +3 | guitars step forward | the scooped wall, but further back | amp mids; push them back to noon or 1 o'clock after a scooping fuzz |
| `overdrive` | `drive_db`, `mix`, `tone_hz` | 0-20, 0-1 | more bite (bass is heard on small speakers) | cleaner | a bass drive with a blend knob around 30%, gain at noon |
| `chorus` | `rate_hz` | 0.1-3 | faster wobble (seasick above ~2 Hz) | slow shimmer | rate at 10 o'clock, depth at 1 |
| | `depth`, `mix` | 0-1 | more watery, dreamier | straighter | |
| | `delay_ms` | 3-20 | thicker doubling | tighter | |
| `tremolo` | `rate` | note value or Hz | faster pulse | slower | synced by ear to eighths or eighth triplets |
| | `depth` | 0-1 | deeper chop | a gentle pulse | |
| | `shape` | sine / square | square: hard on/off chop | sine: smooth | |
| `delay` | `note` | `1/4` ... `1/16` | longer gap between repeats | | dotted eighths for arpeggios, quarters for long notes |
| | `feedback` | 0-0.7 | more repeats | one repeat | 0.25 is about three audible repeats |
| | `mix` | 0-0.5 | more echo | drier | low (10 o'clock); off in the loud sections |
| | `hp_hz` / `lp_hz` | | repeats thinner / darker | | darker repeats sit behind the dry note |
| `reverb` | `room` | 0-1 | bigger, longer | smaller room | plate or hall size |
| | `mix` | 0-0.5 | further away | closer | a send of 10-25% |
| | `predelay_ms` | 0-80 | the attack stays clear before the tail | the attack blurs into the tail | 15-30 ms |
| | `damping` | 0-1 | darker tail | brighter tail | |
| | `hp_hz` | 100-400 | no low end in the tail (kick and bass stay tight) | warmer, muddier tail | |
| `transient` | `attack_db` | -6 to +8 | snappier hits | softer hits | tighter snare tuning, a transient shaper |
| | `sustain_db` | -6 to +6 | longer ring | shorter ring | dampening on the drums |
| `width` | `db` | 0-8 | wider sides above 250 Hz | narrower | |
| `eq` | `points` | | see `eq` | | |
| `gain` | `db` | | louder (the only pedal that changes level) | | |

What the default turns on, and why:
- **Clean guitar**: chorus always; a dotted-eighth delay only where the energy is low (in the loud sections it
  smears into the guitars); a plate with 15 ms pre-delay so each pick attack stays clear.
- **Distorted guitars**: a second fuzz only in the late, loudest sections (energy 0.85+, second half), with
  a slight mid scoop; a deep scoop pushes the guitars behind the mix.
- **Bass**: parallel overdrive at 25% in the loud sections, so the line is heard on phones and earbuds.
- **Drums**: more attack, less ring, and a little room (nothing under 300 Hz goes into it).
- **Lead instrument**: a room, and a quarter-note echo only under a `solo` section.
- **Strings**: a small room, plus a big hall only in `coda` and `outro` sections; earlier, a hall makes the
  strings fight the guitars for space.

## `eq` (clarity EQ)

Per stem, a list of `{"type": "hpf"|"lpf"|"peak"|"lowshelf"|"highshelf", "hz", "db", "q"}`. These are cuts on
purpose: each part gives up the range it does not need. In a loud chorus, distorted guitars can own most of
the energy from 250 Hz to 2 kHz and mask the snare body, the clean guitar and the bass growl; a high-pass on
everything that does not carry low end, a low-mid cut on the guitars and a pocket around 2-2.5 kHz let the
others through. A higher `hz` on a high-pass: thinner, clearer; a deeper cut: more room for the others, less
body for this part.

## `width_db`

Side boost above 250 Hz per stem (dB, 0-8). Up: double-tracked guitars pushed out to the sides, the centre
left to drums, bass and voice. The low end always stays mono, so it is solid on any speaker.

## `drums`

| knob | default | up | down |
|---|---|---|---|
| `comp_threshold_db` / `comp_ratio` | -22 / 4 | (higher threshold, lower ratio) more natural hits | flatter, more even |
| `comp_attack_ms` | 15 | more of each hit gets through before the compressor acts | flatter (2 ms flattens every hit) |
| `comp_release_ms` | 90 | smoother | more pumping |
| `peak_shave_db` | 6 | the master limiter works less, less pumping | sharper drum peaks |
| `extra_shave_db` / `extra_shave_when` | 2 / energy 0.8+ | more shave where the carve lifts the drums | |

Why shave on the drum stem: a master limiter that catches every snare hit turns the whole band down on each
hit, and that pumping is heard as blur. Shaving the drum peaks on the stem, with a fast release, leaves the
rest of the band alone.

## `clarity`

For a band take that sounds dull or soft-edged (`scripts/mix/clarity_fx.py`). Applied to every band stem
after the drum peak shave. **On by default for every band mix:** drum attack, kick duck and mono lows always
run; only `air` waits until it measures a dull band.

| knob | default | up | down / off |
|---|---|---|---|
| `air.mix` | 0.5 | more top end made from the 2.5–6 kHz range (cymbal sizzle, pick edge) on `air.roles` (`scale` per role: strings 0.6). Not on electric guitars: a listener heard that as "hairy" | 0 = off |
| `air.only_if_top_below_db` | -10 | air also on a band that already has some top end | (lower) air only on very dull bands; `null` = always |
| `drum_attack_db` | 2 | the start of each drum hit louder than its ring: drums stand out more on each hit, and the master limiter works harder | 0 = off |
| `kick_duck_db` (below `kick_duck_below_hz` 150) | 3 | the bass's low end steps further aside on each kick | 0 = off |
| `mono_low_hz` | 120 | more of the low end in mono (tighter, centred) | 0 = off |

- **Air measures first.** It runs only when the band's 8–12 kHz is more than 10 dB under its 1–2 kHz
  (`loudness_report.json` -> `clarity.air.band_top_end_db`). A band rendered from a bright demo, or a real
  recording, has its own top end and is left alone.
- **Drum attack against the limiter**, on a test chorus (drums over the band on each hit / limiter p95):
  off +3.6 dB / 1.8 dB; 2 dB +5.1 / 3.1; 3 dB +5.8 / 3.7; 4 dB +6.4 / 4.3. The verse-to-chorus jump moved
  less than 0.3 LU. Before the peak shave the boost did nothing (the shave took it back).
- **An existing `rig.json` keeps its own values.** Keys it lacks are filled from the default, so a song mixed
  before `clarity` existed gets these defaults on its next mix. Set them to 0 there to keep an earlier mix
  exactly as it was.

## `duck_on_drum_hits`

`{"stems": ["role:dist_guitar"], "db": 3, "band_hz": [800, 5000]}`: on each drum hit, those stems dip in that
band for about 80 ms. Up: the snare crack comes through a dense guitar wall. Too much: the wall audibly pumps.

## `carve`

Rules for loud, dense sections, where two parts fight for the same range:
`{"stem", "band_hz" (null = broadband), "db", "when", "if_playing", "scale_by_energy"}`.
- `if_playing`: only where that other part really plays (its section loudness within `playing_within_lu`,
  default 15 LU, of the whole band).
- `scale_by_energy`: half the cut at `energy_min`, the full cut at energy 1. Density grows through a song;
  in a long song the last chorus usually needs about twice the carve of the first.

The default: distorted guitars give 1.2-3.5 kHz (the strings' melody range) to the strings; the strings give
80-400 Hz to guitars and bass; the drums come up 2 dB in the late loud sections (their lead over the band on
each hit shrinks as the arrangement thickens); a solo instrument loses its 250-700 Hz boom. More `db`: more
separation, thinner parts.

## `arc`

One fader for the whole band per section, toward the loudness arc the song was written with.
`reference`: `"demo"` (the demo's section loudness), `"energy"` (`lu_per_energy` LU per 1.0 of energy), or
`"none"`. `max_db` limits the ride (6 dB), `max_db_loudest` the loudest section (8 dB). Generated performances
flatten the arc: quiet sections too loud, the climax too small. The offset is the median section, never one
section: one section played unusually loud would throw all the others off.

## `tone`

`{"ride": true, "strength": 0.5, "max_db": 3, "tilt_db": {"low", "lowmid", "presence"}}`. A generated take
changes colour from section to section (one chorus darker, the next brighter), so one master EQ cannot suit
all of them. Per section, the low (<120 Hz), low-mid (200-600 Hz) and presence (>3.5 kHz) bands are pulled
toward the song's median balance (`strength`: how far), plus a fixed `tilt`. Each section gets its loudness
back afterwards: tone changes colour, not the arc.

With `master.tone_ref` (a WAV), the octave balance is matched to that mix instead: section by section if it is
another mix of this song (same length), or one static balance if it is a different song.
`tone_match_strength` 0-1: how far; `tone_ref_max_db`: the most any octave moves.

## `section_rides`

Per stem, `[{"when": {...}, "db": -2}]`: a level change in the sections a rule selects, with one-bar ramps.
The default lowers the drums 2 dB where the energy is 0.5 or less: generated drummers play quiet sections too
loud, sometimes louder than the instrument that carries the verse.

## `automation`

Fader points drawn per bar: `{"*": [[bar, dB], ...], "<stem key>": [...]}`. Bar 1 is the start; `12.5` is
half way through bar 12. Linear in dB between points, held before the first and after the last. `"*"` moves
the whole band. For a sudden drop put two points close together (`[[40.75, 0], [41.25, -4]]`). Applied last,
so nothing undoes it.

What a real band does, drawn as automation:
- a hushed verse: the drummer plays hats and cross-stick, half as loud (`-3` to `-4` dB on the drums)
- a long build: everyone a step louder every 8 bars, full at the climax, then all stop but one instrument
  (`"*"`: `-4` -> `-2.5` -> `-1` -> `0`, then `-3.5`)
- a fill that pushes into the chorus: bring the drums back to 0 on the last bar before it
- **the stop:** the whole band silent for the last beat before the biggest section, only the held word left
  (4/4, beat 4 of bar 40: `"*": [[40.73, 0], [40.75, -70], [40.985, -70], [41, 0]]`). On one song it raised the step into the last
  chorus by about 1 dB on paper and far more in effect. Let the last word be clean, it stands naked; add no riser or fill

## `score_layers`

Parts the generated band left out, played back from the score with a sampled instrument and set under the
band (`scripts/mix/score_layers.py`, then `master_band.py` adds them):

```json
"score_layers": {"keys_from_score": {"on": true, "part": "Piano", "when": {"energy_max": 0.6},
                 "db_under_band": -14, "offset_ms": 0, "reverb": {"room": 0.5, "damping": 0.6, "mix": 0.22},
                 "lowpass_hz": 7000}}
```

`db_under_band` (or `"sections": {"Verse 1": -13}`): how far under the whole band, per section; -12 to -15 LU
lets the chord colour be heard without covering the band. `offset_ms`: shift to the band's timing (`score_layers.py --suggest` measures it from the drums).
`program`: another GM instrument than the part's. `on: false` removes it.

## `master`

| knob | default | up | down |
|---|---|---|---|
| `hpf_hz` | 28 | less sub rumble | |
| `low_shelf_db` (120 Hz) | -0.5 | more weight | leaner, clearer |
| `presence_db` (3.2 kHz) | 0.5 | voice and leads forward | softer |
| `air_db` (9 kHz shelf) | 1.5 | more air, also more hiss | darker |
| `glue_threshold_db` / `glue_ratio` | -14 / 1.5 | (higher threshold, lower ratio) only the loudest moments are touched; more soft-loud contrast | "glued", flatter, the chorus hits less |
| `lufs` | -14 | louder, but the limiter works harder and the dynamics shrink | more dynamic |
| `true_peak` | -1.0 | | safer for MP3/AAC encoding (-1 is the streaming standard) |
| `end_fade_s` | 2 | a longer fade at the very end | |

Two measured lessons:
- **A low glue threshold flattens the arrangement.** At -20 dB / 1.8:1 the bus compressor works through
  almost the whole song and can take a third or more off the verse-to-chorus jump between mix and master.
  At -14 dB / 1.5:1 it touches only the loudest moments; the jump survives and the limiter works less in
  the chorus. `loudness_report.json` lists the contrasts before and after the master: if they shrink by more
  than 1 LU, raise the threshold.
- **-15 LUFS keeps more soft-loud contrast than -14.** Streaming services turn louder masters down to their
  reference anyway (-14 on most), so a -15 master is 1 dB quieter there and has more life; at -16 (Apple Music)
  there is no difference at all.

## `vocal`

| knob | default | up | down |
|---|---|---|---|
| `vox_db` | 0 | the voice louder everywhere (on top of the section targets) | quieter |
| `hpf_hz` | 90 | thinner, less rumble and breath pops | fuller |
| `box_db` at `box_hz` | -2 at 300 Hz | (less cut) fuller | less boxy |
| `lowmid_db` at `lowmid_hz` | 0 at 450 Hz | | less "box"; -2 to -3 for a voice that is loud but unclear |
| `cut2_db` at `cut2_hz` | 0 at 650 Hz | | a second, narrower cut for a box left at 500–1000 Hz after the 450 Hz cut (typical after voice conversion: the lead stem's 500–1000 Hz was 8 dB over its 1–2 kHz; -6 took it to under 5) |
| `presence_db` (3 kHz) | 2 | words clearer, harder | softer, further back; a dark voice (e.g. after voice conversion) wants 3-4 |
| `shelf5k_db` | 0 | consonants crisper | |
| `air_shelf_db` (10 kHz) | 1.5 | more air, if the voice has any | |
| `air` (exciter, 0-1) | 0 | air made from the 3-7 kHz band, for a voice with nothing above 12 kHz (EQ cannot boost what is not there) | |
| `deess` | 5-9 kHz, -30 dB, 4:1 | (lower threshold, higher ratio) softer "s" | more sibilance |
| `comp1` / `comp2` | 3:1 fast, 2:1 slow | steadier voice over a loud band | more natural dynamics |
| `level` | by energy: 0 -> +3.5, 0.5 -> +3, 1 -> +2.5 dB | voice over the band where it sings, set after `front.density` and before the rider; `by_role`, `by_name` override | |
| `leveller` | 400 ms, strength 0.5, +-4 dB | evens out loud and soft phrases | more phrasing left |
| `reverb` | plate, 90 ms pre-delay, send -21 dB | further away, bigger | drier, closer |
| `echo` | `1/8`, feedback 0.25, send -26 dB | more repeats, more space | |
| `harmony_db` / `harmony_pan` | -6 / 0.3 | harmony louder / wider | measured where both sing, so the level of the harmony file itself doesn't matter |
| `doubles.levels` (only with `--doubles`) | last chorus -9 dB, other choruses -11 dB, elsewhere none | fuller, wider choruses | a plain single voice. A list of `{"when", "db"}`: the first rule that fits a section counts; each of the two sits this far under the lead |
| `doubles.pan` / `doubles.lowpass_hz` | 0.7 / 5000 | wider / brighter: more shimmer, more double "s" | narrower / darker |
| `throws` | `[]` | words sent into a longer echo: `"7"` = the last word of lyric line 7, `"7:stay"`, or `[t0, t1]` in s | |
| `echo.throw_note` / `throw_feedback` / `throw_db` | `1/4` / 0.35 / -6 | longer gap / more repeats / louder answer | |
| `delivery.breath` (only `delivery.py`) | verse -3 dB, outro -1, chorus -2 with `pulse` 1, bridge -4 with 0.6, else -5 | airier, closer; too much is hiss | cleaner. A whisper of the same voice, against the voice's own sound above `breath_above_hz` 1800. `pulse`: the noise beats with the vocal cords, for sections sung loud |
| `delivery.grit` (only `delivery.py`) | choruses 0.26, last one 0.32, bridge 0.12 | rougher, more pressed | cleaner. Parallel saturation below `grit_below_hz` 3500, its level trembling by `grit_shake` 0.75 (0 = a steady buzz) |
| `band_duck` | 3.5 dB in 1.5-4 kHz | more room for the words in the guitars, keys and strings | the band less affected |
| `climax` | on, margin 1 dB, max 4 dB | | |
| `front.rider_db` | 2.5 | the voice kept further over the band in 1-4 kHz, phrase by phrase (lifts up to `rider_max_up_db` 5, cuts at most `rider_max_down_db` 1.5) | closer to the band; 0 = off |
| `front.ms_carve_db` | 3.5 | a bigger hole in the CENTRE of `carve_roles` at 1-4 kHz while the voice sings (their width stays) | the band less affected; 0 = off |
| `front.density` | 0.25 | parallel compression + soft saturation: denser, closer, quiet syllables up | more natural dynamics; 0 = off |
| `front.fx_duck_db` | 5 | reverb/echo step back further while the voice sings (they bloom in the gaps) | 0 = off |
| `front.deess_last_db` | -8 | (higher, e.g. -6) fewer 's' sounds caught | (lower, e.g. -10) catches more; 0 = off. The LAST stage of the voice |
| `front.deess_low` | 3.3-5.4 kHz, -13 dB, most 12 dB | (lower threshold) a softer "s" | (`max_db` 0) off. Converted voices hiss at 4-4.5 kHz, below the other de-esser: measured, an "s" was as loud as the vowels before it |
| `front.deess_last_max_db` | 8 | the most the 's' band is turned down. If a lower threshold changes nothing, this cap is being hit: raise it (12–14) | |

Measured lessons:
- **In front, not louder.** A voice that sounds blended in usually measures +1 to +2 LU over the band, under
  half of its singing time louder than the band in 1-4 kHz, and a reverb return only ~8 dB under the dry
  voice. The `front` defaults plus reverb -21 / echo -26 / pre-delay 90 ms took such a mix to +4.7 LU, 74%
  and -17.7 dB (`scripts/check/vocal_front.py` measures all three). Past about +6 LU it turns into karaoke.
- **Make it louder, and the low-mids come along.** When you raise the voice, also deepen `lowmid_db`
  (e.g. -7 -> -10).
- **The de-esser comes after the brightening.** Presence, the 5 kHz shelf and the exciter all raise the
  sibilants; a de-esser placed before them misses what they add.
- **About +1.5 dB over a loud chorus, not 0.** With the voice level with the band, many words that are clear
  in the voice alone are lost in the full mix. `scripts/check/intelligibility.py`
  measures it; `compare.py` shows it next to the loudness.
- **A loud but unclear voice has too much 250-1000 Hz, not too little level.** `vocal_minus_band_octaves_db`
  in the report shows it per octave: cut `lowmid_db`, raise `presence_db` and `shelf5k_db`, add `air`, and
  bring `vox_db` down a little rather than up. A measured starting point for an AI or voice-converted lead:
  `--set lowmid_db=-7 presence_db=4.5 shelf5k_db=4 air=0.25 vox_db=-1` (it raised the words heard in the mix
  by 6-14 points per section; listen for harsh "s" sounds and lower `shelf5k_db` or `air` if so).
- **The climax rule.** A voice makes the sung sections louder; after the master normalises the whole song, an
  instrumental climax drops below the sung choruses. The rule finds the loudest section of the instrumental,
  and if it is no longer the loudest with the voice in, lifts the whole mix (band and voice together) from
  there on (or only that section, when it is in the first half) by up to `max_lift_db`, until it leads by
  its instrumental margin (at most `margin_db`).

How a singer and engineer would do the same: a dynamic microphone or a large-diaphragm condenser a hand's
width away, a de-esser, a 3:1 compressor with a fast attack (about 5 ms) catching 3-6 dB, a plate reverb of
about 1.5 s with 80-100 ms pre-delay (ducked by the voice), an eighth-note echo low in the mix; the engineer rides the vocal fader
phrase by phrase.

## The reports

`mix/<name>/loudness_report.json`: master loudness and true peak, loudness per section, the soft-loud
contrasts before and after the master, how hard the limiter worked per section (`gr_p95_db` over about 1.5 dB
in a loud section is heard as squashing), the arc ride, the tone moves, the carve, and for a vocal mix the
voice minus the band per section and per octave and what the climax rule did.
