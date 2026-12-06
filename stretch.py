"""Paulstretch-style extreme time stretching, with a few extensions.

The core is Nasca Octavian Paul's idea: take overlapping windows of the input, keep each
window's magnitude spectrum, give every bin a random phase, and overlap-add the results
while reading the input far more slowly than the output is written.

Extensions over the classic algorithm (each can be turned off):

- Multi-resolution: the spectrum is split into bands with power-complementary crossovers,
  and each band is stretched with its own window (long for bass, short for treble).
- Stereo width: 0 gives both channels the same random phases (a coherent, mono-compatible
  image that keeps the original panning); 1 is classic Paulstretch (each channel
  independent, very wide, no solid centre).
- Pitch focus: bins near the pitch classes of the song's key, or of the chord playing at
  that point of the input, are kept and the rest pulled down, so a stretch sits
  consonantly under other material. Frame loudness is compensated.
- Low/high cut, gain, fades.

Output is written in chunks straight to an Ogg Vorbis file, so a stretch of any length
needs only a few hundred MB of memory. Random phases come from a generator seeded per
(seed, band, frame), so a render is reproducible and chunk boundaries are seamless.
"""

from dataclasses import dataclass, field, asdict
import math

import numpy as np
import scipy.fft as sfft
import soundfile as sf

# (low Hz, high Hz or None, window seconds). Crossovers are an octave wide.
DEFAULT_BANDS = [(0.0, 220.0, 1.6), (220.0, 2400.0, 0.6), (2400.0, None, 0.2)]

PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


@dataclass
class StretchSettings:
    stretch: float = 8.0          # output length / input length
    window: float = 0.5           # seconds, when multires is off
    multires: bool = True
    bands: list = field(default_factory=lambda: [list(b) for b in DEFAULT_BANDS])
    width: float = 0.5            # 0 = coherent stereo, 1 = classic (independent channels)
    focus: float = 0.0            # 0..1, pull the spectrum toward pitch classes
    focus_mode: str = "chord"     # "key" (the song's scale) or "chord" (local chroma)
    focus_cents: float = 30.0     # width of the kept region around each pitch
    lowcut: float = 0.0           # Hz, 0 = off
    highcut: float = 0.0          # Hz, 0 = off
    gain_db: float = 0.0
    fade: float = 4.0             # seconds of fade in and out
    seed: int = 1

    @classmethod
    def from_dict(cls, d):
        known = {k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------- spectral masks

def _smoothstep_octaves(freqs, edge, octaves=1.0):
    """0 below edge/2^(oct/2), 1 above edge*2^(oct/2), raised-cosine in between (log axis)."""
    with np.errstate(divide="ignore"):
        x = (np.log2(np.maximum(freqs, 1e-6) / edge) / octaves) + 0.5
    x = np.clip(x, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * x)


def band_masks(freqs, bands):
    """Power-complementary masks (sum of squares = 1) for a list of (lo, hi, window) bands."""
    edges = [b[1] for b in bands[:-1]]
    ups = [_smoothstep_octaves(freqs, e) for e in edges]  # 0 below the edge, 1 above
    masks = []
    for i in range(len(bands)):
        p = np.ones_like(freqs)
        if i > 0:
            p = p * ups[i - 1]
        if i < len(bands) - 1:
            p = p * (1.0 - ups[i])
        masks.append(p)
    total = np.sum(masks, axis=0)
    total[total == 0] = 1.0
    return [np.sqrt(m / total) for m in masks]  # power complementary


def cut_mask(freqs, lowcut, highcut):
    m = np.ones_like(freqs)
    with np.errstate(divide="ignore", invalid="ignore"):
        if lowcut and lowcut > 0:  # 4th-order Butterworth magnitudes
            m = m / np.sqrt(1.0 + (lowcut / np.maximum(freqs, 1e-6)) ** 8)
        if highcut and highcut > 0:
            m = m / np.sqrt(1.0 + (freqs / highcut) ** 8)
    return m


def pitch_layout(freqs, cents_width):
    """Per bin: (pitch class index, closeness 0..1 to that pitch, how much focus applies)."""
    f = np.maximum(freqs, 1e-6)
    midi = 69.0 + 12.0 * np.log2(f / 440.0)
    nearest = np.round(midi)
    pc = (nearest.astype(np.int64) % 12)
    dev = (midi - nearest) * 100.0
    closeness = np.exp(-0.5 * (dev / max(cents_width, 1.0)) ** 2)
    # Focus applies from ~35 Hz to ~5 kHz; above that it fades out so the air stays.
    applies = _smoothstep_octaves(freqs, 35.0, 1.0) * (1.0 - _smoothstep_octaves(freqs, 5000.0, 1.5))
    return pc, closeness, applies


# ---------------------------------------------------------------------------- key / chord analysis

_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
MAJOR_SCALE = [0, 2, 4, 5, 7, 9, 11]
MINOR_SCALE = [0, 2, 3, 5, 7, 8, 10]


def detect_key(chroma):
    """Krumhansl-Schmuckler on a summed chroma vector. Returns (tonic 0..11, 'major'|'minor')."""
    v = np.asarray(chroma, dtype=np.float64)
    best = (-2.0, 0, "major")
    for tonic in range(12):
        for name, prof in (("major", _MAJOR), ("minor", _MINOR)):
            r = np.corrcoef(v, np.roll(prof, tonic))[0, 1]
            if r > best[0]:
                best = (r, tonic, name)
    return best[1], best[2]


def key_weights(tonic, mode):
    w = np.zeros(12)
    for step in (MAJOR_SCALE if mode == "major" else MINOR_SCALE):
        w[(tonic + step) % 12] = 1.0
    return w


def chord_weights(chroma_frame, keep=4):
    """Weights for the strongest few pitch classes of a local chroma vector."""
    c = np.asarray(chroma_frame, dtype=np.float64)
    if c.max() <= 1e-9:
        return np.ones(12)
    order = np.argsort(c)[::-1]
    w = np.zeros(12)
    top = c[order[0]]
    for i in order[:keep]:
        w[i] = (c[i] / top) ** 0.5
    return w


# ---------------------------------------------------------------------------- the stretch

_M32 = 0xFFFFFFFF


def _hash32(t):
    """lowbias32 integer hash on an int64 tensor holding 32-bit values (wrapping products)."""
    t = t & _M32
    t = t ^ (t >> 16)
    t = (t * 0x7FEB352D) & _M32
    t = t ^ (t >> 15)
    t = (t * 0x846CA68B) & _M32
    return t ^ (t >> 16)


def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _Band:
    def __init__(self, sr, window_s, mask, s, torch, dev):
        self.W = max(256, int(round(window_s * sr / 2)) * 2)
        self.H = self.W // 4
        win = np.hanning(self.W + 1)[:-1]  # periodic Hann
        freqs = sfft.rfftfreq(self.W, 1.0 / sr)
        m = mask(freqs) * cut_mask(freqs, s.lowcut, s.highcut)
        # Periodic Hann at 75% overlap: frames with random phases add in power, so this gain
        # keeps the output as loud as the input.
        self.gain = 1.0 / math.sqrt(np.mean(win ** 2) * np.sum(win ** 2) / self.H)
        self.win = torch.tensor(win, dtype=torch.float32, device=dev)
        self.mask = torch.tensor(m, dtype=torch.float32, device=dev)
        self.nb = len(freqs)
        self.bins = torch.arange(self.nb, dtype=torch.int64, device=dev)
        self.pitch = None
        if s.focus > 0:
            pc, close, applies = pitch_layout(freqs, s.focus_cents)
            self.pitch = (torch.tensor(pc, device=dev),
                          torch.tensor(close, dtype=torch.float32, device=dev),
                          torch.tensor(applies * s.focus, dtype=torch.float32, device=dev))


def render(x, sr, settings, out_path, chroma=None, chroma_hop=None, key=None,
           progress=None, chunk_seconds=30.0, ogg_quality=0.7, cancel=None):
    """Stretch x (frames, channels float32) and write an Ogg Vorbis file.

    chroma: (12, T) chroma of the source song with hop chroma_hop seconds (for focus_mode
    "chord"); key: (tonic, mode) for focus_mode "key". progress(fraction) is called per chunk;
    cancel() returning True stops the render. Returns the output length in seconds.
    Runs on the GPU when torch sees one."""
    import torch
    import torch.nn.functional as F
    dev = _device()
    s = settings
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    n_in, ch = x.shape
    stretch = max(1.0, float(s.stretch))
    n_out = int(n_in * stretch)

    bands = [tuple(b) for b in s.bands] if (s.multires and s.bands) else [(0.0, None, s.window)]
    built = []
    for i, (_, _, w) in enumerate(bands):
        mask = (lambda f: np.ones_like(f)) if len(bands) == 1 else (lambda i: lambda f: band_masks(f, bands)[i])(i)
        built.append(_Band(sr, w, mask, s, torch, dev))

    pad = max(b.W for b in built)
    xp = torch.zeros((ch, n_in + 2 * pad), dtype=torch.float32, device=dev)
    xp[:, pad:pad + n_in] = torch.from_numpy(np.ascontiguousarray(x.T)).to(dev)

    fixed_weights = None
    if s.focus > 0:
        if s.focus_mode == "key" and key is not None:
            fixed_weights = key_weights(*key)
        elif s.focus_mode == "key" or chroma is None:
            fixed_weights = np.ones(12)  # nothing to go on
    width = float(np.clip(s.width, 0.0, 1.0))
    out_gain = 10 ** (s.gain_db / 20.0)
    fade_n = int(s.fade * sr)
    chunk = int(chunk_seconds * sr)
    seed_h = int(_hash32(torch.tensor([int(s.seed) * 0x9E3779B1 + 0x632BE5AB])).item())

    import queue
    import threading
    q = queue.Queue(maxsize=3)
    failure = []

    def writer():  # Vorbis encoding runs here, alongside the GPU work for the next chunk
        try:
            with sf.SoundFile(str(out_path), "w", samplerate=sr, channels=ch, format="OGG", subtype="VORBIS",
                              compression_level=1.0 - ogg_quality) as f:  # libsndfile: 0 = best quality
                while True:
                    item = q.get()
                    if item is None:
                        return
                    for w0 in range(0, len(item), 4096):  # the encoder overflows the stack on big writes
                        f.write(item[w0:w0 + 4096])
        except Exception as e:  # reported after the render loop
            failure.append(e)
            while q.get() is not None:
                pass

    thread = threading.Thread(target=writer, daemon=True)
    thread.start()
    try:
        for c0 in range(0, n_out, chunk):
            if cancel is not None and cancel():
                raise RuntimeError("cancelled")
            c1 = min(n_out, c0 + chunk)
            buf = torch.zeros((ch, c1 - c0), dtype=torch.float32, device=dev)
            for bi, b in enumerate(built):
                half = b.W // 2
                k_first = max(0, (c0 - half) // b.H + 1)
                k_last = min((c1 + half) // b.H, (n_out + half) // b.H)
                if k_last < k_first:
                    continue
                ks = torch.arange(k_first, k_last + 1, dtype=torch.int64, device=dev)
                nf = len(ks)
                centres = ks.double() * b.H / stretch  # input sample at each frame's centre
                starts = torch.round(centres).long() + pad - half
                idx = starts[:, None] + torch.arange(b.W, device=dev)[None, :]
                frames = xp[:, idx] * b.win  # (ch, nf, W)
                mag = torch.fft.rfft(frames, dim=-1).abs() * b.mask

                if b.pitch is not None:
                    pc, close, applies = b.pitch
                    if fixed_weights is not None:
                        wts = np.tile(fixed_weights, (nf, 1))
                    else:
                        ci = np.clip((centres.cpu().numpy() / sr / chroma_hop).astype(np.int64), 0, chroma.shape[1] - 1)
                        wts = np.stack([chord_weights(chroma[:, j]) for j in ci])
                    wts = torch.tensor(wts, dtype=torch.float32, device=dev)
                    fm = (1.0 - applies) + applies * (wts[:, pc] * close)  # (nf, nb)
                    before = (mag ** 2).sum(dim=(0, 2))
                    mag = mag * fm
                    after = (mag ** 2).sum(dim=(0, 2))
                    comp = torch.sqrt(torch.where(after > 1e-12, before / after.clamp_min(1e-12), torch.ones_like(after)))
                    mag = mag * comp.clamp(max=4.0)[None, :, None]

                # Random phases from a counter-based hash of (seed, band, frame, bin, stream):
                # one shared set per frame plus a per-channel offset scaled by width.
                fh = _hash32((ks * 0x85EBCA77 + bi * 0xC2B2AE3D) ^ seed_h)  # (nf,)
                def uniform(stream):
                    h = _hash32(fh[:, None] ^ ((b.bins * 8 + stream) * 0x27D4EB2F))
                    return (h.float() / 4294967296.0) * (2 * math.pi) - math.pi
                common = uniform(0)
                phase = torch.stack([common + width * uniform(c + 1) for c in range(ch)])
                y = torch.fft.irfft(torch.polar(mag, phase), n=b.W, dim=-1) * (b.win * b.gain)

                # Overlap-add the regularly spaced frames, then place them in the chunk.
                ola = F.fold(y.transpose(1, 2), output_size=(1, (nf - 1) * b.H + b.W),
                             kernel_size=(1, b.W), stride=(1, b.H)).reshape(ch, -1)
                o0 = k_first * b.H - half - c0
                a0, a1 = max(0, o0), min(c1 - c0, o0 + ola.shape[1])
                if a1 > a0:
                    buf[:, a0:a1] += ola[:, a0 - o0:a1 - o0]

            out = buf.cpu().numpy().T.astype(np.float64)
            if fade_n > 0:
                t = np.arange(c0, c1)
                env = np.clip(np.minimum(t / fade_n, (n_out - 1 - t) / fade_n), 0.0, 1.0)
                out *= env[:, None] ** 2
            out *= out_gain
            np.clip(out, -1.0, 1.0, out=out)
            q.put(np.ascontiguousarray(out, dtype=np.float32))
            if failure:
                break
            if progress:
                progress(c1 / n_out)
    finally:
        q.put(None)
        thread.join()
    if failure:
        raise failure[0]
    return n_out / sr

def _median_filter(S, size, dim, torch, chunk=512):
    """Median filter of a (freq, time) tensor along one axis, in chunks to bound memory."""
    import torch.nn.functional as F
    half = size // 2
    if dim == 1:  # along time
        P = F.pad(S[None], (half, half), mode="reflect")[0]
        out = torch.empty_like(S)
        for t0 in range(0, S.shape[1], chunk):
            t1 = min(S.shape[1], t0 + chunk)
            out[:, t0:t1] = P[:, t0:t1 + 2 * half].unfold(1, size, 1).median(dim=-1).values
        return out
    return _median_filter(S.T.contiguous(), size, 1, torch, chunk).T


def split_harmonic(x, sr, percussive_keep=1.0, n_fft=4096, hop=1024, kernel=31):
    """Return x with its percussive part scaled by percussive_keep.

    Median-filter harmonic/percussive separation (Fitzgerald 2010, as librosa's hpss with
    soft masks): a median along time keeps sustained partials, one along frequency keeps
    broadband hits. Runs on the GPU when there is one."""
    if percussive_keep >= 0.999:
        return x
    import torch
    dev = _device()
    win = torch.hann_window(n_fft, device=dev)
    out = np.empty_like(x)
    for c in range(x.shape[1]):
        sig = torch.from_numpy(np.ascontiguousarray(x[:, c])).to(dev)
        S = torch.stft(sig, n_fft, hop, window=win, return_complex=True)
        mag = S.abs()
        H = _median_filter(mag, kernel, 1, torch)
        P = _median_filter(mag, kernel, 0, torch)
        h2, p2 = H ** 2, P ** 2
        mask_h = h2 / (h2 + p2 + 1e-10)
        y = torch.istft(S * (mask_h + percussive_keep * (1.0 - mask_h)), n_fft, hop, window=win, length=x.shape[0])
        out[:, c] = y.cpu().numpy()
    return out
