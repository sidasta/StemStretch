"""Song processing: separate a finished mix into stems, analyse it, stretch each stem.

Separation borrows the BS-Roformer-SW model and code from the sibling yarg-stem-separator
project (set STEMSTRETCH_SEPARATOR to its folder if it lives elsewhere).

A song's working folder, work/<slug>/:
    song.json       name, source path, sample rate, length, detected key
    stems/*.flac    the separated stems at the original tempo (24-bit)
    chroma.npy      12 x T chroma of the harmonic stems, for chord-following focus
    settings.json   global stretch settings, per-stem stretch settings, mixer state
    render/*.ogg    the stretched stems, plus classic.ogg (the whole mix, classic Paulstretch)
    render/manifest.json   which settings each render was made with
    export/         mixdowns, and <slug>-fmod.zip (stems for the StemStretch FMOD plug-in)
"""

import hashlib
import io
import json
import shutil
import struct
import zipfile
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

import stretch as st

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
SEPARATOR = Path(os.environ.get("STEMSTRETCH_SEPARATOR", ROOT.parent / "yarg-stem-separator"))

# The model's outputs, in the order the page lists them.
STEMS = ["vocals", "guitar", "piano", "other", "bass", "drums"]
STEM_LABELS = {"vocals": "Vocals", "guitar": "Guitar", "piano": "Keys / piano", "other": "Other (strings, synths, fx)",
               "bass": "Bass", "drums": "Drums"}
CHROMA_HOP_S = 0.1

GLOBAL_DEFAULTS = {"stretch": 8.0, "seed": 1, "fade": 4.0}

# Per-stem starting points. "percussive" is how much of the stem's percussive part
# (attacks, consonants, hits) is kept before stretching: 0 = tonal part only.
STEM_DEFAULTS = {
    "vocals": dict(width=0.35, focus=0.4, focus_mode="chord", percussive=0.3, lowcut=120.0, highcut=0.0, gain_db=0.0),
    "guitar": dict(width=0.6, focus=0.5, focus_mode="chord", percussive=0.2, lowcut=80.0, highcut=0.0, gain_db=0.0),
    "piano": dict(width=0.5, focus=0.4, focus_mode="chord", percussive=0.15, lowcut=0.0, highcut=0.0, gain_db=0.0),
    "other": dict(width=0.7, focus=0.3, focus_mode="chord", percussive=0.5, lowcut=0.0, highcut=0.0, gain_db=0.0),
    "bass": dict(width=0.0, focus=0.7, focus_mode="chord", percussive=0.1, lowcut=0.0, highcut=1200.0, gain_db=0.0,
                 multires=False, window=2.0, fmod_mono=True),
    "drums": dict(width=0.8, focus=0.0, focus_mode="chord", percussive=0.0, lowcut=60.0, highcut=0.0, gain_db=-9.0),
}
# Shared by every stem unless its own defaults say otherwise.
# fmod_mono: Export for FMOD writes the stem as mono (half the size; the plug-in plays it on both
# channels and its width control still spreads it). Doesn't affect the page's renders.
BASE_STEM = dict(enabled=True, multires=True, window=0.5, bands=[list(b) for b in st.DEFAULT_BANDS],
                 focus_cents=30.0, fmod_mono=False)

# A stem whose loudest sample is below this is treated as empty (the separator found nothing for
# it): the page says so and Export for FMOD leaves it out. Real stems peak far above it (-17 dBFS
# and up in the test songs); empty ones are separator residue at -50 dBFS and below.
SILENT_PEAK_DB = -40.0
WAVE_POINTS = 500

CLASSIC = dict(multires=False, window=0.25, width=1.0, focus=0.0, lowcut=0.0, highcut=0.0, gain_db=0.0)


def slugify(name):
    s = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()
    return s or "song"


def song_dir(slug):
    d = (WORK / slug).resolve()
    if WORK.resolve() not in d.parents:
        raise ValueError("bad song id")
    return d


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path, data):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def default_settings():
    stems = {}
    for name in STEMS:
        d = dict(BASE_STEM)
        d.update(STEM_DEFAULTS[name])
        stems[name] = d
    mix = {name: {"volume_db": 0.0, "mute": False, "solo": False} for name in STEMS}
    return {"global": dict(GLOBAL_DEFAULTS), "stems": stems, "mix": mix}


def load_settings(slug):
    s = read_json(song_dir(slug) / "settings.json") or {}
    d = default_settings()
    d["global"].update(s.get("global", {}))
    for name in STEMS:
        d["stems"][name].update(s.get("stems", {}).get(name, {}))
        d["mix"][name].update(s.get("mix", {}).get(name, {}))
    return d


def save_settings(slug, settings):
    current = load_settings(slug)
    for part in ("global", "stems", "mix"):
        for k, v in (settings.get(part) or {}).items():
            if part == "global":
                current["global"][k] = v
            elif k in current[part]:
                current[part][k].update(v)
    write_json(song_dir(slug) / "settings.json", current)
    return current


def stretch_settings(settings, stem):
    """The StretchSettings a stem renders with (its own settings plus the global ones)."""
    d = dict(settings["stems"][stem]) if stem != "classic" else dict(CLASSIC)
    d.update(stretch=settings["global"]["stretch"], seed=settings["global"]["seed"], fade=settings["global"]["fade"])
    return st.StretchSettings.from_dict(d)


def render_key(settings, stem):
    """Fingerprint of everything that affects a stem's render (to show which are out of date)."""
    d = stretch_settings(settings, stem).to_dict()
    if stem != "classic":
        d["percussive"] = settings["stems"][stem].get("percussive", 1.0)
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------- processing steps

def _stemsplit():
    if str(SEPARATOR) not in sys.path:
        sys.path.insert(0, str(SEPARATOR))
    import stemsplit
    return stemsplit


def read_audio(path):
    return _stemsplit().read_audio(path)


def create_song(source_path):
    """Register a song from an audio file. Returns its slug (existing one if already added)."""
    source = Path(source_path).resolve()
    base = slugify(source.stem)
    WORK.mkdir(exist_ok=True)
    for d in sorted(WORK.glob(base + "*")):
        info = read_json(d / "song.json") or {}
        if info.get("source") == str(source):
            return d.name
    slug, n = base, 2
    while (WORK / slug).exists():
        slug, n = f"{base}-{n}", n + 1
    d = WORK / slug
    d.mkdir(parents=True)
    write_json(d / "song.json", {"name": source.stem, "source": str(source), "added": time.time(), "state": "queued"})
    return slug


def update_info(slug, **kw):
    p = song_dir(slug) / "song.json"
    info = read_json(p, {})
    info.update(kw)
    write_json(p, info)
    return info


def separate(slug, progress):
    d = song_dir(slug)
    info = read_json(d / "song.json")
    progress("Reading audio", 0.0)
    mix, sr = read_audio(info["source"])
    progress("Separating stems (BS-Roformer)", 0.05)
    ss = _stemsplit()
    stems = ss.separate(mix, sr, ss.DEFAULT_MODEL)
    (d / "stems").mkdir(exist_ok=True)
    for i, name in enumerate(STEMS):
        data = stems.get(name)
        if data is None:
            data = np.zeros_like(mix)
        sf.write(str(d / "stems" / f"{name}.flac"), np.clip(data, -1, 1), sr, subtype="PCM_24")
        progress("Writing stems", 0.8 + 0.2 * (i + 1) / len(STEMS))
    update_info(slug, sr=sr, channels=mix.shape[1], seconds=len(mix) / sr)


def analyse(slug, progress):
    """Chroma of the harmonic stems (everything but drums) and the song's key."""
    import librosa
    d = song_dir(slug)
    progress("Analysing harmony", 0.0)
    total = None
    sr = None
    for name in STEMS:
        if name == "drums":
            continue
        x, sr = sf.read(str(d / "stems" / f"{name}.flac"), dtype="float32", always_2d=True)
        total = x.mean(axis=1) if total is None else total + x.mean(axis=1)
    y = librosa.resample(total, orig_sr=sr, target_sr=22050)
    hop = int(round(CHROMA_HOP_S * 22050))
    chroma = librosa.feature.chroma_cqt(y=y, sr=22050, hop_length=hop)
    # Smooth over ~2 s so the focus follows chords, not individual notes.
    from scipy.ndimage import uniform_filter1d
    chroma = uniform_filter1d(chroma, size=int(2.0 / CHROMA_HOP_S), axis=1)
    np.save(d / "chroma.npy", chroma.astype(np.float32))
    tonic, mode = st.detect_key(chroma.sum(axis=1))
    update_info(slug, key=[tonic, mode], key_name=f"{st.PITCH_CLASSES[tonic]} {mode}",
                chroma_hop=hop / 22050)
    progress("Analysing harmony", 1.0)


def render_stem(slug, stem, progress, cancel=None):
    d = song_dir(slug)
    info = read_json(d / "song.json")
    settings = load_settings(slug)
    s = stretch_settings(settings, stem)
    (d / "render").mkdir(exist_ok=True)
    out = d / "render" / f"{stem}.ogg"
    tmp = d / "render" / f"{stem}.part.ogg"
    if stem == "classic":
        x, sr = read_audio(info["source"])
    else:
        x, sr = sf.read(str(d / "stems" / f"{stem}.flac"), dtype="float32", always_2d=True)
        keep = float(settings["stems"][stem].get("percussive", 1.0))
        if keep < 0.999:
            progress(f"{stem}: removing attacks", 0.0)
            x = st.split_harmonic(x, sr, keep)
    chroma = np.load(d / "chroma.npy") if (d / "chroma.npy").exists() else None
    key = tuple(info["key"]) if info.get("key") else None
    t = time.time()
    seconds = st.render(x, sr, s, tmp, chroma=chroma, chroma_hop=info.get("chroma_hop", CHROMA_HOP_S), key=key,
                        progress=lambda f: progress(f"{stem}: stretching", f), cancel=cancel)
    os.replace(tmp, out)
    man_path = d / "render" / "manifest.json"
    man = read_json(man_path, {})
    man[stem] = {"key": render_key(settings, stem), "seconds": seconds, "rendered": time.time(),
                 "took": round(time.time() - t, 1)}
    write_json(man_path, man)


def export_mix(slug, fmt, progress):
    """Mix the rendered stems with the saved mixer state into export/<slug>-<stretch>x.<fmt>."""
    d = song_dir(slug)
    settings = load_settings(slug)
    mix = settings["mix"]
    soloed = [n for n in STEMS if mix[n]["solo"]]
    live = [n for n in STEMS if (n in soloed if soloed else not mix[n]["mute"])
            and settings["stems"][n].get("enabled", True) and (d / "render" / f"{n}.ogg").exists()]
    if not live:
        raise RuntimeError("Nothing to export: every stem is muted or unrendered.")
    files = [sf.SoundFile(str(d / "render" / f"{n}.ogg")) for n in live]
    gains = [10 ** (mix[n]["volume_db"] / 20) for n in live]
    try:
        sr, ch, frames = files[0].samplerate, files[0].channels, max(f.frames for f in files)
        (d / "export").mkdir(exist_ok=True)
        name = f"{slug}-{settings['global']['stretch']:g}x"
        out = d / "export" / f"{name}.{fmt}"
        kw = dict(format="FLAC", subtype="PCM_24") if fmt == "flac" else dict(format="OGG", subtype="VORBIS",
                                                                              compression_level=0.2)
        block = sr * 10
        with sf.SoundFile(str(out), "w", samplerate=sr, channels=ch, **kw) as w:
            for b0 in range(0, frames, block):
                acc = np.zeros((min(block, frames - b0), ch), dtype=np.float32)
                for f, g in zip(files, gains):
                    data = f.read(len(acc), dtype="float32", always_2d=True)
                    acc[:len(data)] += data * g
                np.clip(acc, -1, 1, out=acc)
                for w0 in range(0, len(acc), 4096):
                    w.write(acc[w0:w0 + 4096])
                progress("Exporting mix", min(1.0, (b0 + block) / frames))
    finally:
        for f in files:
            f.close()
    return out


# ---------------------------------------------------------------------------- export for FMOD

# The StemStretch FMOD plug-in's parameters, in its order: (class, name, default, range).
FMOD_PARAMS = [
    ("DataPluginParameter", "Source", None, None),
    ("FloatPluginParameter", "Stretch", 8.0, (1, 100)),
    ("FloatPluginParameter", "Window", 0.25, (0.02, 4)),
    ("FloatPluginParameter", "Width", 1.0, (0, 1)),
    ("IntPluginParameter", "Seed", 1, (0, 1000000)),
    ("FloatPluginParameter", "Position", 0.0, (0, 36000)),
    ("FloatPluginParameter", "Gain", 0.0, (-60, 12)),
    ("BoolPluginParameter", "Multires", True, None),
    ("FloatPluginParameter", "LowCut", 0.0, (0, 2000)),
    ("FloatPluginParameter", "HighCut", 0.0, (0, 20000)),
    ("FloatPluginParameter", "Focus", 0.0, (0, 1)),
    ("IntPluginParameter", "FocusMode", 1, (0, 1)),
    ("IntPluginParameter", "Tonic", 0, (0, 11)),
    ("IntPluginParameter", "Scale", 0, (0, 1)),
    ("FloatPluginParameter", "FocusCents", 30.0, (5, 100)),
]
FMOD_PLUGIN_DIR = Path(os.environ.get("STEMSTRETCH_FMOD", ROOT.parent / "stemstretch-fmod"))


def fmod_params(settings, info, stem):
    """A stem's StemStretch settings as the FMOD plug-in's parameter values (clamped to its ranges)."""
    s = stretch_settings(settings, stem)
    tonic, mode = (info.get("key") or [0, "major"])
    values = {
        "Stretch": s.stretch, "Window": s.window, "Width": s.width, "Seed": int(s.seed),
        "Gain": s.gain_db + settings["mix"][stem]["volume_db"], "Multires": bool(s.multires),
        "LowCut": s.lowcut or 0.0, "HighCut": s.highcut or 0.0, "Focus": s.focus,
        "FocusMode": 0 if s.focus_mode == "key" else 1, "Tonic": int(tonic), "Scale": 1 if mode == "minor" else 0,
        "FocusCents": s.focus_cents,
    }
    notes = []
    for cls, name, _, rng in FMOD_PARAMS:
        if rng and name in values:
            v = min(max(values[name], rng[0]), rng[1])
            if v != values[name]:
                notes.append(f"{name} {values[name]:g} is outside the plug-in's {rng[0]:g}-{rng[1]:g}; using {v:g}")
            values[name] = v
    if s.multires and [list(b) for b in s.bands] != [list(b) for b in st.DEFAULT_BANDS]:
        notes.append("custom bands: the plug-in uses the default three")
    return values, notes


FMOD_VORBIS_QUALITY = 0.5  # libsndfile's Vorbis quality; the stretch's output differs from the lossless stem's by about 35 dB


def _riff_chunk(tag, body):
    return tag + struct.pack("<I", len(body)) + body + (b"\0" if len(body) % 2 else b"")


def _sstem(x, sr, chroma, hop_s):
    """A StemStretch stem for the FMOD plug-in: RIFF form "SSTM" holding the stem as Ogg Vorbis
    ("ogg " chunk) and the song's chroma ("ssch": u32 version 1, f32 hop seconds, u32 count,
    count * 12 f32). The plug-in keeps the Vorbis compressed and decodes it as it plays."""
    buf = io.BytesIO()
    buf.name = "stem.ogg"
    with sf.SoundFile(buf, "w", samplerate=sr, channels=x.shape[1], format="OGG", subtype="VORBIS",
                      compression_level=1.0 - FMOD_VORBIS_QUALITY) as f:  # libsndfile: 0 = best quality
        y = np.clip(x, -1, 1)
        for w0 in range(0, len(y), 4096):  # the encoder overflows the stack on big writes
            f.write(y[w0:w0 + 4096])
    body = b"SSTM" + _riff_chunk(b"ogg ", buf.getvalue())
    if chroma is not None:
        c = np.ascontiguousarray(chroma.T, dtype="<f4")  # (T, 12)
        body += _riff_chunk(b"ssch", struct.pack("<IfI", 1, float(hop_s), c.shape[0]) + c.tobytes())
    return b"RIFF" + struct.pack("<I", len(body)) + body


STUDIO_SCRIPT = r"""// Made by StemStretch's "Export for FMOD". Adds event:/StemStretch/%(name)s: one track per stem,
// each a StemStretch plug-in instrument under a loop region, so it plays until stopped.
// Game parameters (shared by every StemStretch event in the project, so the game uses the same names):
//   SongPosition  seconds into the original song; set it to jump every stem there together.
//   <Stem>Volume  0..1 per stem (BassVolume, DrumsVolume...), 1 = as exported; changes fade over 2 s.
// 1. Copy the .sstem files next to this script into your FMOD Studio project's Assets folder (its
//    root, not a subfolder), and stemstretch.dll and stemstretch.plugin.js into its Plugins folder.
// 2. With Studio closed:  fmodstudiocl -script "%(script)s" YourProject.fspro
//    (or, with the project open, run it from Studio's console: studio.system.require("D:/path/to/this.js").
//    Use forward slashes: in a JavaScript string a backslash starts an escape, so "D:\Games\x.js" is read
//    as "D:Gamesx.js".)
var Stems = %(stems)s;
var Params = %(params)s;
var SongSeconds = %(song_seconds)s;
var VolumeFadeSeconds = 2;
// Track volume (dB) for a stem volume parameter of 0..1: linear in amplitude, so a fade sounds even.
var VolumeCurve = [[0, -80], [0.1, -20], [0.25, -12], [0.5, -6], [0.75, -2.5], [1, 0]];

var project = studio.project;
var workspace = project.workspace;

function stemFile(path)
{
	var found = null;
	workspace.masterAssetFolder.assets.forEach(function (a) { if (a.isOfType("DataFile") && a.assetPath === path) found = a; });
	if (!found)
	{
		found = project.create("DataFile");
		found.assetPath = path;
	}
	return found;
}

// A game parameter on the event, reusing the project's preset of that name if there is one.
function gameParameter(event, name, max, initial, seekSeconds)
{
	var preset = project.lookup("parameter:/" + name);
	var parameter;
	if (preset)
	{
		parameter = preset.parameter;
		if (parameter.maximum < max)
		{
			parameter.maximum = max;
		}
		event.addGameParameter(preset);
	}
	else
	{
		parameter = event.addGameParameter({name: name, type: project.parameterType.User, min: 0, max: max}).preset;
		parameter.initialValue = initial;
		if (seekSeconds > 0)
		{
			var seek = parameter.addModulator("SeekModulator", "cursorPosition");
			seek.speedAscending = 1 / seekSeconds; // range per second
			seek.speedDescending = 1 / seekSeconds;
		}
	}
	return parameter;
}

function automate(object, property, parameter, points)
{
	var curve = object.addAutomator(property).addAutomationCurve(parameter);
	points.forEach(function (pt) { curve.addAutomationPoint(pt[0], pt[1]); });
}

var path = "event:/StemStretch/" + %(name_json)s;
if (project.lookup(path))
{
	console.log(path + " exists; delete it first to make it again");
}
else
{
	var folder = project.lookup("event:/StemStretch");
	if (!folder)
	{
		folder = project.create("EventFolder");
		folder.name = "StemStretch";
		folder.folder = workspace.masterEventFolder;
	}
	var bank = project.lookup("bank:/StemStretch");
	if (!bank)
	{
		bank = project.create("Bank");
		bank.name = "StemStretch";
		bank.folder = workspace.masterBankFolder;
	}
	var event = workspace.addEvent(%(name_json)s, false);
	event.folder = folder;
	var songPosition = gameParameter(event, "SongPosition", SongSeconds, 0, 0);
	Stems.forEach(function (stem)
	{
		var track = event.addGroupTrack(stem.label);
		automate(track.mixerGroup, "volume", gameParameter(event, stem.volume, 1, 1, VolumeFadeSeconds), VolumeCurve);
		var sound = track.addSound(event.timeline, "PluginSound", 0, 10);
		var plugin = project.create("Plugin");
		plugin.identifier = "StemStretch";
		sound.plugin = plugin;
		Params.forEach(function (spec)
		{
			var p = project.create(spec[0]);
			p.name = spec[1];
			if (spec[0] === "DataPluginParameter")
			{
				p.referenceableData = stemFile(stem.file);
			}
			else
			{
				p.value = stem.values.hasOwnProperty(spec[1]) ? stem.values[spec[1]] : spec[2];
			}
			if (spec[0] === "FloatPluginParameter")
			{
				p.curve = "{(0.000000," + spec[3][0].toFixed(6) + ")(1.000000," + spec[3][1].toFixed(6) + ")}";
			}
			if (spec[0] === "IntPluginParameter")
			{
				p.minimumValue = spec[3][0];
				p.maximumValue = spec[3][1];
			}
			plugin.relationships.pluginParameters.add(p);
			if (spec[1] === "Position")
			{
				automate(p, "value", songPosition, [[0, 0], [SongSeconds, SongSeconds]]);
			}
		});
	});
	var loop = project.create("LoopRegion");
	loop.position = 0;
	loop.length = 10;
	loop.timeline = event.timeline;
	loop.markerTrack = event.markerTracks[0];
	event.relationships.banks.add(bank);
	if (!project.save())
	{
		throw new Error("save failed");
	}
	console.log("made " + path + " with " + Stems.length + " stem(s), SongPosition and " +
		Stems.map(function (s) { return s.volume; }).join(", "));
}
"""


def _db(v):
    return round(20 * float(np.log10(max(float(v), 1e-9))), 1)


def stem_levels(slug):
    """Per stem: peak and RMS in dBFS, whether it's empty (see SILENT_PEAK_DB) and a waveform of
    WAVE_POINTS peak values (0..1, linear). Cached in levels.json, redone when a stem file changes."""
    d = song_dir(slug)
    cache = read_json(d / "levels.json", {})
    out, changed = {}, False
    for stem in STEMS:
        p = d / "stems" / f"{stem}.flac"
        if not p.exists():
            continue
        stamp = [p.stat().st_size, int(p.stat().st_mtime)]
        c = cache.get(stem)
        if not c or c.get("stamp") != stamp:
            with sf.SoundFile(str(p)) as f:
                per = max(1, -(-f.frames // WAVE_POINTS))
                wave, peak, sq, n = [], 0.0, 0.0, 0
                for block in f.blocks(blocksize=per * 64, dtype="float32", always_2d=True):
                    a = np.abs(block).max(axis=1)
                    peak = max(peak, float(a.max()) if len(a) else 0.0)
                    sq += float(np.square(block, dtype=np.float64).sum())
                    n += block.size
                    k = -(-len(a) // per)
                    a = np.pad(a, (0, k * per - len(a)))
                    wave += a.reshape(k, per).max(axis=1).tolist()
            c = {"stamp": stamp, "peak_db": _db(peak), "rms_db": _db(np.sqrt(sq / max(n, 1))),
                 "wave": [round(v, 3) for v in wave]}
            changed = True
        c["silent"] = c["peak_db"] < SILENT_PEAK_DB
        out[stem] = c
    if changed:
        write_json(d / "levels.json", out)
    return {k: {kk: vv for kk, vv in v.items() if kk != "stamp"} for k, v in out.items()}


def export_fmod(slug, progress):
    """Writes export/<slug>-fmod.zip: each live stem (as the mixer has it: mute, solo, volume) as a
    .sstem (Ogg Vorbis with the song's chroma) with its percussive part already reduced, a Studio
    script that builds an event from them with each stem's settings, and the plug-in if it's built."""
    d = song_dir(slug)
    info = read_json(d / "song.json")
    settings = load_settings(slug)
    mix = settings["mix"]
    soloed = [n for n in STEMS if mix[n]["solo"]]
    live = [n for n in STEMS if (n in soloed if soloed else not mix[n]["mute"])
            and settings["stems"][n].get("enabled", True) and (d / "stems" / f"{n}.flac").exists()]
    levels = stem_levels(slug)
    silent = [n for n in live if levels.get(n, {}).get("silent")]
    live = [n for n in live if n not in silent]
    if not live:
        raise RuntimeError("Nothing to export: every stem is muted, disabled or empty.")
    chroma = np.load(d / "chroma.npy") if (d / "chroma.npy").exists() else None
    hop_s = info.get("chroma_hop", CHROMA_HOP_S)
    out_dir = d / "export" / "fmod"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    stems, notes = [], []
    for i, stem in enumerate(live):
        progress(f"{stem}: preparing for FMOD", i / len(live))
        x, sr = sf.read(str(d / "stems" / f"{stem}.flac"), dtype="float32", always_2d=True)
        if settings["stems"][stem].get("fmod_mono") and x.shape[1] > 1:
            x = x.mean(axis=1, keepdims=True)
        keep = float(settings["stems"][stem].get("percussive", 1.0))
        if keep < 0.999:
            x = st.split_harmonic(x, sr, keep)
        name = f"{slug}_{stem}.sstem"
        (out_dir / name).write_bytes(_sstem(x, sr, chroma, hop_s))
        values, stem_notes = fmod_params(settings, info, stem)
        notes += [f"{stem}: {n}" for n in stem_notes]
        # Studio drops a track name with a "/" in it (it reads as a path).
        stems.append({"label": STEM_LABELS[stem].split(" (")[0].replace(" / ", " & "), "file": name, "values": values,
                      "volume": stem.capitalize() + "Volume"})
        if x.shape[1] == 1:
            notes.append(f"{stem}: exported in mono")
    script = f"stemstretch_{slug}.js"
    (out_dir / script).write_text(STUDIO_SCRIPT % {
        "name": info["name"], "script": script, "name_json": json.dumps(info["name"]),
        "stems": json.dumps(stems, indent=1), "params": json.dumps([list(p) for p in FMOD_PARAMS]),
        "song_seconds": int(np.ceil(info.get("seconds") or 600))}, encoding="utf-8")
    for f in ("build/stemstretch.dll", "src/stemstretch.plugin.js"):
        if (FMOD_PLUGIN_DIR / f).exists():
            shutil.copy2(FMOD_PLUGIN_DIR / f, out_dir)
    readme = [f"{info['name']}, for the StemStretch FMOD plug-in instrument ({len(live)} stems: {', '.join(live)}).",
              f"See {script} for how to add it to a Studio project. From Studio's console, with forward slashes:",
              f'  studio.system.require("D:/path/to/{script}")',
              "",
              "The event has game parameters for scripted moments (shared by every StemStretch event in the project):",
              "  - SongPosition: seconds into the original song. Set it to jump every stem there together.",
              "  - " + ", ".join(s["volume"] for s in stems) + ": 0..1 per stem (1 = as exported).",
              "    A change fades over 2 s (a Seek modulator on the parameter); set before the event starts, it's immediate."]
    left_out = [f"{n} ({'empty: peak below %g dBFS' % SILENT_PEAK_DB if n in silent else 'not rendered' if not settings['stems'][n].get('enabled', True) else 'not soloed' if soloed else 'muted'})"
                for n in STEMS if n not in live and (d / "stems" / f"{n}.flac").exists()]
    if left_out:
        readme += ["", "Left out: " + ", ".join(left_out) + "."]
    if notes:
        readme += ["", "Differences from the page's settings:"] + [f"  - {n}" for n in notes]
    (out_dir / "README.txt").write_text("\n".join(readme) + "\n", encoding="utf-8")
    progress("Zipping", 0.95)
    z = d / "export" / f"{slug}-fmod.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(out_dir.iterdir()):
            zf.write(f, f"{slug}-fmod/{f.name}")
    progress("Zipping", 1.0)
    return z


def process(slug, progress, cancel=None):
    """Everything for a new song: separate, analyse, render every stem and the classic version."""
    d = song_dir(slug)
    if not (d / "settings.json").exists():
        write_json(d / "settings.json", default_settings())
    if not all((d / "stems" / f"{n}.flac").exists() for n in STEMS):
        update_info(slug, state="separating")
        separate(slug, progress)
    if not (d / "chroma.npy").exists():
        update_info(slug, state="analysing")
        analyse(slug, progress)
    update_info(slug, state="rendering")
    settings = load_settings(slug)
    man = read_json(d / "render" / "manifest.json", {})
    for stem in STEMS + ["classic"]:
        if stem != "classic" and not settings["stems"][stem].get("enabled", True):
            continue
        if man.get(stem, {}).get("key") == render_key(settings, stem) and (d / "render" / f"{stem}.ogg").exists():
            continue  # already rendered with these settings (e.g. resuming after a restart)
        render_stem(slug, stem, progress, cancel)
    update_info(slug, state="ready")


def song_summary(slug):
    d = song_dir(slug)
    info = read_json(d / "song.json", {})
    settings = load_settings(slug) if (d / "settings.json").exists() else default_settings()
    man = read_json(d / "render" / "manifest.json", {})
    renders = {}
    for stem in STEMS + ["classic"]:
        p = d / "render" / f"{stem}.ogg"
        if p.exists() and stem in man:
            renders[stem] = {"url": f"/files/{slug}/render/{stem}.ogg?v={int(p.stat().st_mtime)}",
                             "seconds": man[stem]["seconds"],
                             "stale": man[stem]["key"] != render_key(settings, stem)}
    originals = {}
    for stem in STEMS:
        p = d / "stems" / f"{stem}.flac"
        if p.exists():
            originals[stem] = f"/files/{slug}/stems/{stem}.flac?v={int(p.stat().st_mtime)}"
    exports = [{"name": p.name, "url": f"/files/{slug}/export/{p.name}?v={int(p.stat().st_mtime)}"}
               for p in sorted((d / "export").glob("*")) if p.suffix in (".flac", ".ogg", ".zip") and ".part" not in p.name] \
        if (d / "export").exists() else []
    return {"slug": slug, "info": info, "settings": settings, "renders": renders, "originals": originals,
            "levels": stem_levels(slug) if originals else {},
            "exports": exports, "stems": STEMS, "labels": STEM_LABELS}


def list_songs():
    if not WORK.exists():
        return []
    out = []
    for d in sorted(WORK.iterdir(), key=lambda p: (read_json(p / "song.json", {}).get("added", 0)), reverse=True):
        info = read_json(d / "song.json")
        if info:
            out.append({"slug": d.name, "name": info.get("name"), "state": info.get("state"),
                        "key_name": info.get("key_name"), "seconds": info.get("seconds")})
    return out


if __name__ == "__main__":  # python pipeline.py <audio file>: process from the command line
    for arg in sys.argv[1:]:
        slug = create_song(arg)
        process(slug, lambda msg, f: print(f"\r{msg}: {f * 100:5.1f}%   ", end="", flush=True))
        print(f"\n{slug}: done")
