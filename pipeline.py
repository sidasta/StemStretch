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
    export/         mixdowns
"""

import hashlib
import json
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
                 multires=False, window=2.0),
    "drums": dict(width=0.8, focus=0.0, focus_mode="chord", percussive=0.0, lowcut=60.0, highcut=0.0, gain_db=-9.0),
}
# Shared by every stem unless its own defaults say otherwise.
BASE_STEM = dict(enabled=True, multires=True, window=0.5, bands=[list(b) for b in st.DEFAULT_BANDS],
                 focus_cents=30.0)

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
               for p in sorted((d / "export").glob("*")) if p.suffix in (".flac", ".ogg") and ".part" not in p.name] \
        if (d / "export").exists() else []
    return {"slug": slug, "info": info, "settings": settings, "renders": renders, "originals": originals,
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
