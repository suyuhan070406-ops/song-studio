# song-studio

A Claude Code skill for making a complete, original song with Claude, from the first idea to a
release-ready folder, on your own Mac.

You bring the taste and the ears. Claude:
- writes and arranges with you;
- renders a band that plays the written score;
- sings it (optionally in your own timbre, with your consent);
- mixes and masters it;
- measures everything and tells you exactly what to listen for.

## What it does

1. **Brief and writing.** Lyrics with correct English prosody (stressed syllables on the high and long
   notes), melody, chords, form, and a part for every instrument, all in one `song.json`.
2. **Score.** MIDI, a melody sheet for a human singer, timed lyrics, and a prosody check.
3. **Demo.** A soundfont render of every part, to hear the arrangement before any AI is involved.
4. **AI band.** [ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5) covers the demo section by section:
   several takes per section, the best kept by measuring whether the written chords are heard.
5. **Stems.** [Demucs](https://github.com/facebookresearch/demucs) separation, refined by the score.
6. **Band mix.** A "rig" (`rig.json`): effects per stem that switch per section, fader automation, parts
   re-added from the score, and a gentle master that keeps the soft-loud.
7. **Vocal.**
   - An expressive guide vocal (text-to-speech words, re-pitched with WORLD, with human gestures).
   - A range check first: a melody far above your speaking voice can never sound like you, so it is moved before anything is sung.
   - ACE-Step sings it, alone (`--solo`) or over the band.
   - Optionally [Seed-VC](https://github.com/Plachtaa/seed-vc) gives it your own timbre: freer pitch movement, the best of
     several conversions for every line.
   - The consonants a converter swallows are put back from the sung take; doubles in the choruses.
   - A harmony is made from the lead itself.
8. **Vocal mix and master.** A tone chain against boxiness, consonants and air, section-aware levels, and a
   climax that stays loudest.
9. **Checks.** Chords heard, mud and clarity per section, loudness and contrasts, words heard in the mix,
   A/B comparisons between versions.
10. **Delivery.** Masters, stems, a DAWproject (Studio One, Bitwig, Cubase), the rig, the reports, and a
    README per version.

There is also an optional route through Suno's official MCP.

## Requirements

- An Apple Silicon Mac (M1 or later), macOS 14+, 16 GB RAM or more recommended, and about 30 GB free disk.
- [uv](https://docs.astral.sh/uv/) and git.
- [Claude Code](https://claude.com/claude-code).

## Install

```bash
git clone https://github.com/suyuhan070406-ops/song-studio ~/.claude/skills/song-studio
bash ~/.claude/skills/song-studio/scripts/setup/install_mac.sh
python3 ~/.claude/skills/song-studio/scripts/setup/doctor.py
```

The installer:
- sets up the Python environments;
- clones ACE-Step 1.5 and Seed-VC at tested commits, with a small Apple-Silicon patch for Seed-VC;
- downloads the GeneralUser GS soundfont;
- writes `~/.config/song-studio/config.json`.

Model weights download on first use.

## Use

Ask Claude Code for a song: *"Let's write a song about ..."*, *"Make an instrumental in 6/8 that ..."*,
*"My mix sounds muddy and the vocal sounds AI, help"*. The skill guides the session.

To see the pipeline run end to end on the included example:

```bash
W=~/Music/song-studio/example; mkdir -p "$W"
cp ~/.claude/skills/song-studio/templates/song.example.json "$W/song.json"
python ~/.claude/skills/song-studio/scripts/run.py "$W" --demo-band     # score -> demo -> band mix (no AI band)
python ~/.claude/skills/song-studio/scripts/run.py "$W"                 # the full pipeline (needs the ACE-Step server)
```

## What's in the repo

```
SKILL.md                 how Claude runs a session (read by Claude Code)
references/              the method: workflow, songwriting, arrangement, ACE-Step, vocals, mixing,
                         rig knobs, measurements, Suno, release, lessons
templates/               song.example.json: a complete 50-second example song spec
rig/default_rig.json     the mixing desk every song starts from
scripts/run.py           runs the pipeline stages in order
scripts/score/           song.json -> score, MIDI, melody sheet, prosody check, soundfont demo
scripts/band/            ACE-Step server and client, AI band render, stem separation, single parts, the layered guitar wall
scripts/vocal/           guide vocal, AI singing, own-timbre conversion, consonants, harmony, vocal metrics
scripts/mix/             band master, clarity tools, score layers, vocal mix and master, the effects rig
scripts/check/           chords heard, mud, clarity, words heard, natural or synthetic, version comparison
scripts/release/         DAWproject export, versioned release folder
scripts/setup/           Mac installer, doctor, Seed-VC Apple Silicon patch
```

Every script runs on its own (`python scripts/<group>/<name>.py <work folder> --help`) and documents what it
reads and writes.

## Honest limits

- Claude cannot hear. Every decision is backed by a measurement and then checked by your ears; the skill
  says so and asks.
- Result level: a polished demo with release-grade technical specs. A real lead vocal, real players and a
  mix done by ear are what make a song independent-release level. `references/release.md` explains the
  ladder.
- Voice conversion is only for your own voice, with your consent.
- Hosted generators and models have their own licences. Check them before releasing anything commercially,
  and declare AI use where distributors ask.

## Credits

Built on:
- ACE-Step 1.5;
- Demucs;
- Seed-VC;
- WORLD / pyworld;
- mlx-whisper;
- Spotify's pedalboard;
- pyloudnorm;
- tinysoundfont;
- the GeneralUser GS soundfont by S. Christian Collins.

Each is under its own licence.

## Licence

MIT (see LICENSE).
