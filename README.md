# StemStretch

Paulstretch, stem by stem. Give it a finished song; it splits it into stems, works out the
key and chords, and stretches each stem with its own settings into a long ambient piece.
A web page lets you listen to the result, mute and solo stems, tweak each stem's settings,
re-render, and export a mixdown.

Start it with **`Start StemStretch.bat`** (opens http://localhost:8790/), then drop a song
on the page or paste its path. Everything runs locally.

It borrows the separation model (BS-Roformer-SW) and Python setup from
[yarg-stem-separator](https://github.com/sidasta/yarg-stem-separator), which must sit next to this folder (or set
`STEMSTRETCH_SEPARATOR` to its folder). Run that project's launcher once first.

## What happens to a song

1. **Separation** into vocals, guitar, keys/piano, other, bass and drums (~1 minute on the GPU).
2. **Analysis**: a chroma of everything except drums, smoothed over ~2 s, and the song's
   key (Krumhansl-Schmuckler).
3. **Stretch** of each stem with its own settings, plus a "classic Paulstretch" render of
   the whole mix for comparison. A 7-minute song at 8× (56 minutes out) takes 20–30 s per stem on an
   RTX 5060 Ti; a whole song, separation included, is about 4 minutes.

Each stem's row shows the separated stem's waveform (click it to play from there) with its peak
and RMS level. A stem that peaks below −40 dBFS is marked **empty**: the separator found nothing
for it (that's separator residue, typically −50 dBFS or lower, while real stems peak at −17 dBFS
or louder).

Working files live in `work/<song>/` (stems, settings, renders, exports, and `levels.json`, the
waveforms' cache). Delete a song's folder to remove it.

## The stretch (`stretch.py`)

The classic algorithm: overlapping windows, keep each window's magnitude spectrum, give
every bin a random phase, overlap-add while reading the input `stretch` times slower.
Additions, all per stem:

| Setting | What it does |
| --- | --- |
| Multi-resolution | Splits the spectrum at 220 Hz and 2.4 kHz (power-complementary, one-octave crossovers) and stretches each band with its own window: by default 1.6 s for the lows (clean, steady bass), 0.6 s mids, 0.2 s highs (shimmer instead of smear). |
| Stereo width | 0 gives both channels the same random phases, so the original panning and a solid centre survive. 1 is classic Paulstretch: independent channels, very wide, hollow centre. |
| Pitch focus | Keeps the bins near the notes of the chord playing at that point of the song (or the song's key) and pulls the rest down; loudness is compensated per frame. Applies between ~35 Hz and ~5 kHz. |
| Attacks kept | Median-filter harmonic/percussive separation before stretching: 0 stretches only the tonal part, so picking, consonants and hits don't turn into noise wash. |
| Low/high cut, gain, fades | Plain spectral filters (4th-order Butterworth magnitudes) and level. |

Random phases come from a counter-based hash of (seed, band, frame, bin, channel), so a
render is reproducible for a given seed, and chunks join seamlessly. Rendering is done in
30-second chunks on the GPU (torch) and streamed to Ogg Vorbis, so length is limited only
by disk space.

Command line, without the page: `python pipeline.py "path\to\song.wav"` (with
yarg-stem-separator's Python).

## Export for FMOD

**Export for FMOD** (next to the OGG and FLAC exports) gets a song ready for the StemStretch FMOD
plug-in instrument ([stemstretch-fmod](https://github.com/sidasta/stemstretch-fmod), cloned next to this folder), so a game stretches the stems while it plays instead of
shipping long renders. It writes `export/<song>-fmod.zip` with:

- **One `.sstem` per kept stem.** Stems that are muted (or not soloed, when any is), switched off
  with "Render this stem", or empty are left out. A stem with **Mono for FMOD** ticked in its
  settings (bass, by default) is written in mono, which halves its size; the plug-in plays it on
  both channels and its width control still spreads it. Each stem
  is unstretched, with its percussive part already reduced as set on the page, and Ogg Vorbis
  compressed. The plug-in keeps it compressed and decodes it as it plays. Each one carries the
  song's chroma, so chord focus in the game follows the song's chords. A seven-minute song's six
  stems come to about 17 MB.
- **`stemstretch_<song>.js`.** This Studio script builds `event:/StemStretch/<song>` in
  `bank:/StemStretch`: one track per stem, each a StemStretch instrument with that stem's settings
  (the mixer's volume goes into its Gain) under a loop region. It also gives the event game
  parameters for scripted moments, shared by every StemStretch event in the project so the game
  uses the same names:
  - **SongPosition**: seconds into the original song, automating every stem's Position. Setting
    it jumps all the stems there together (a cut: crossfade two instances for a smooth change).
  - **`<Stem>Volume`** (`BassVolume`, `DrumsVolume`…): 0 to 1 per stem, 1 as exported, mapped to
    the track's volume evenly in amplitude. A Seek modulator makes a change fade over 2 seconds;
    a value set before the event starts applies at once. A silent stem keeps its place in the
    song, so it comes back in time.
- **`stemstretch.dll` and `stemstretch.plugin.js`**, if the plug-in has been built.
- **`README.txt`.** It lists the stems left out and why, the stems written in mono, and any setting
  the plug-in can't match, such as custom bands or a stretch above 100.

To use it, copy the `.sstem` files into the Studio project's `Assets` folder (its root) and the plug-in into
its `Plugins` folder. Then run `fmodstudiocl -script stemstretch_<song>.js YourProject.fspro`.
