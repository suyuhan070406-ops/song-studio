# The Suno route (optional)

Suno makes full songs with vocals from a style prompt and lyrics, and can cover an uploaded track.
- Use it when the person has an account and wants it.
- A common split: this pipeline writes the song (lyrics, melody, chords, an instrumental); Suno sings it, or
  re-performs it.

## Access: the official MCP only

- Use Suno's own MCP server: `claude mcp add --transport http --scope user suno https://api.suno.com/mcp`.
  The person then authorises it with `/mcp` (OAuth in their browser).
- **Do not use** community "Suno APIs" that read browser cookies, solve captchas, or resell access with API
  keys. They break Suno's terms and put the person's account at risk.
- **Every call that spends credits needs the person's explicit yes,** with the cost stated first
  (`audio-costs`). Reading the library, listening and waiting are free.
- **Never publish or share a song** unless asked to.
- Free plans: few credits a month, limited models, and songs not licensed for commercial use. Say so before
  anyone plans a release.

## Prompt craft

**Style box** (up to about 1000 characters; keep it much shorter)
- Vocal description first, then 2–3 genres, 2–3 key instruments, then production and mood.
- 4–10 strong descriptors beat a wall of text; each must add information.
- Feel words over theory words ("haunting", not "C minor"). BPM, key and meter are often ignored.
- **Never artist or band names.**
- Exclude box: 2–4 bare words (`choir`, not `no choir`).

**Lyrics box**
- Everything outside square brackets is sung. Parentheses may become backing vocals.
- One tag per section with a short cue: `[Verse 1 - hushed]`. Three descriptors or fewer per tag.
- `[Short Instrumental Intro]` instead of a bare `[Intro]`. Solo tags (`[Saxophone Solo]`) take no lyrics
  under them. `[End]` after the outro is the strongest stop.
- Keep sections to 8 lines or fewer, with no punctuation at line ends. Put stressed syllables where the
  downbeats will be.

**Keeping a written arrangement:**
- Upload the instrumental and use a cover with high audio influence (about 80% or more). Meter and form
  survive; a text prompt alone loses unusual meters.
- Covers have a maximum duration (360 s on some plans), so a longer song needs splitting or an edit.

## Uploads and the copyright matcher

- Uploads are checked against existing recordings. False positives happen: original instrumentals, and even
  synthetic test tones, have been rejected as "matching an existing recording".
- **Never try to dodge the matcher** (pitch-shifting, added noise, re-encoding). Tell the person, and draft a
  short appeal to Suno support for them to send if they want.

## Flow

1. `audio-upload-create` → upload the file to the returned URL → `audio-upload-complete` → `audio-wait`.
2. Confirm the cost and get a yes → `audio-covers-create` (style, lyrics, audio influence) → `audio-wait`
   → `audio-listen`.
3. Stems if needed (confirm the cost), or split locally with Demucs (`scripts/band/separate.py` works on any
   file).
4. Mix the Suno vocal over this pipeline's band with `scripts/mix/mix_vocal.py` if the person prefers that
   band.
