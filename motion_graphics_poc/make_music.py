#!/usr/bin/env python3
"""Three original background-music beds for the 100-taka Short.

Every sound is synthesized here from sine waves and filtered noise: no samples, no
third-party recordings, nothing downloaded. The tracks therefore carry no third-party
copyright and can be reused, remixed and published without restriction.

    .venv/bin/python motion_graphics_poc/make_music.py              # all three
    .venv/bin/python motion_graphics_poc/make_music.py --track 2    # one of them
    .venv/bin/python motion_graphics_poc/make_music.py --stats      # print stem levels

Output (44.1 kHz, 16-bit stereo, 21.0 s each):
    assets/music/track1_upbeat.wav    ~120 BPM   bright, driving, tech / marketing
    assets/music/track2_lofi.wav       ~87 BPM   warm, relaxed lo-fi
    assets/music/track3_playful.wav   ~109 BPM   light, bouncy marimba

Each track starts on the first frame and lands a final hit at MUSIC_HIT (20.45 s), right
after the last spoken line, then rings out to silence at DURATION (21.0 s); both come
from timeline.py. Every track is written for whole bars up to that hit: 11 bars
(track 1), 8 bars (track 2) and 10 bars (track 3). Since the twenty-second pass the
video is shorter, so each track now runs a little faster than its nominal tempo
(about 129, 94 and 117 BPM against 120, 87 and 109). The same seed is used on every
run, so the files are reproducible.

The balance was set from measurements, not by ear: every track is checked with
`--stats` and with the octave-band table in the project notes.
"""
from __future__ import annotations

import argparse
import wave
from pathlib import Path

import numpy as np

from timeline import DURATION, MUSIC_HIT

SR = 44100
DUR = DURATION
N = int(SR * DUR)
TAIL = SR * 3                      # scratch room for release tails; cut at N
TAU = 2.0 * np.pi
OUT = Path(__file__).resolve().parent.parent / "assets" / "music"


# ----------------------------------------------------------------------------- helpers
def hz(midi):
    """MIDI note number -> frequency in Hz (A4 = 69 = 440 Hz)."""
    return 440.0 * 2.0 ** ((midi - 69) / 12.0)


def tt(seconds):
    return np.arange(int(seconds * SR)) / SR


def fade(x, fin=0.002, fout=0.01):
    """Short linear fades so no note starts or ends with a click."""
    x = x.copy()
    a = min(int(fin * SR), len(x) // 2)
    b = min(int(fout * SR), len(x) // 2)
    if a > 0:
        x[:a] *= np.linspace(0.0, 1.0, a)
    if b > 0:
        x[-b:] *= np.linspace(1.0, 0.0, b)
    return x


def shape(x, gain_fn):
    """Zero-phase FFT filter: scale the spectrum by gain_fn(frequency in Hz)."""
    n = len(x) + 4096
    spec = np.fft.rfft(x, n)
    freq = np.fft.rfftfreq(n, 1.0 / SR)
    return np.fft.irfft(spec * gain_fn(freq), n)[:len(x)]


def lowpass(fc, order=4):
    return lambda f: 1.0 / np.sqrt(1.0 + (f / fc) ** (2 * order))


def highpass(fc, order=4):
    return lambda f: 1.0 / np.sqrt(1.0 + (fc / np.maximum(f, 1e-6)) ** (2 * order))


def bandpass(lo, hi, order=2):
    return lambda f: highpass(lo, order)(f) * lowpass(hi, order)(f)


def dip(f0, depth_db, width=0.9):
    """Gentle bell cut around f0, `width` octaves wide, to leave room for the voice."""
    g = 10.0 ** (depth_db / 20.0)
    return lambda f: 1.0 - (1.0 - g) * np.exp(-0.5 * (np.log2(np.maximum(f, 1.0) / f0) / width) ** 2)


def shelf(f0, gain_db, high=True):
    """Smooth first-order shelf: reaches half of its gain at f0."""
    g = 10.0 ** (gain_db / 20.0)
    if high:
        return lambda f: 1.0 + (g - 1.0) * f ** 2 / (f ** 2 + f0 ** 2)
    return lambda f: 1.0 + (g - 1.0) * f0 ** 2 / (f ** 2 + f0 ** 2)


class Stem:
    """A stereo track that mono notes are mixed into (constant-power pan)."""

    def __init__(self):
        self.buf = np.zeros((N + TAIL, 2))

    def add(self, t, sig, gain=1.0, pan=0.0):
        i = int(round(t * SR))
        if i < 0:
            sig, i = sig[-i:], 0
        if i >= len(self.buf):
            return
        n = min(len(sig), len(self.buf) - i)
        a = (pan + 1.0) * np.pi / 4.0
        self.buf[i:i + n, 0] += sig[:n] * (gain * np.cos(a))
        self.buf[i:i + n, 1] += sig[:n] * (gain * np.sin(a))

    def out(self, hp=None):
        x = self.buf[:N].copy()
        if hp:
            for c in range(2):
                x[:, c] = shape(x[:, c], highpass(hp, 2))
        return x


# -------------------------------------------------------------------------- instruments
def pluck(f, d=0.5, decay=0.22, bright=0.78, tilt=0.9, nh=10):
    """Additive pluck: upper harmonics start strong and die faster, like a closing filter."""
    t = tt(d)
    s = np.zeros_like(t)
    for h in range(1, nh + 1):
        if f * h > 0.42 * SR:
            break
        s += (bright ** (h - 1)) / h ** tilt * np.sin(TAU * f * h * t) * np.exp(-t / (decay / (1.0 + 0.5 * (h - 1))))
    return fade(s, 0.002, 0.02)


def marimba(f, d=0.8, decay=0.28):
    """Marimba bar: fundamental plus the 4th and ~10th partials that die quickly."""
    t = tt(d)
    s = np.sin(TAU * f * t) * np.exp(-t / decay)
    s += 0.42 * np.sin(TAU * 4 * f * t) * np.exp(-t / (decay * 0.22))
    if 9.2 * f < 0.42 * SR:
        s += 0.16 * np.sin(TAU * 9.2 * f * t) * np.exp(-t / (decay * 0.07))
    return fade(s, 0.001, 0.02)


def bell(f, d=1.3, decay=0.50, upper=0.36):
    """Soft glockenspiel / vibraphone tone with two inharmonic partials."""
    t = tt(d)
    s = np.sin(TAU * f * t) * np.exp(-t / decay)
    s += upper * np.sin(TAU * 2.76 * f * t) * np.exp(-t / (decay * 0.35))
    s += 0.12 * np.sin(TAU * 5.40 * f * t) * np.exp(-t / (decay * 0.15))
    return fade(s, 0.001, 0.03)


def keys(f, d, vel=1.0):
    """FM electric piano: a bright bark that mellows as the note rings."""
    t = tt(d + 0.35)
    idx = 0.55 + 1.9 * vel * np.exp(-t / 0.30)
    s = np.sin(TAU * f * t + idx * np.sin(TAU * f * t))
    s += 0.25 * vel * np.sin(TAU * 4 * f * t) * np.exp(-t / 0.06)          # tine attack
    amp = np.minimum(t / 0.004, 1.0) * (0.5 + 0.5 * np.exp(-t / 0.45))
    rel = np.where(t > d, np.exp(-(t - d) / 0.08), 1.0)
    return fade(s * amp * rel * vel, 0.001, 0.02)


def pad(freqs, d, attack=0.09, release=0.35, seed=0, h2=0.34, h3=0.14):
    """Three slightly detuned voices per note, slow attack, no sharp edges."""
    rng = np.random.default_rng(seed)
    t = tt(d + release)
    s = np.zeros_like(t)
    for f in freqs:
        for det in (-0.0035, 0.0, 0.0035):
            ff = f * (1.0 + det)
            p = rng.uniform(0.0, TAU, 3)
            s += (np.sin(TAU * ff * t + p[0]) + h2 * np.sin(TAU * 2 * ff * t + p[1])
                  + h3 * np.sin(TAU * 3 * ff * t + p[2]))
    env = np.minimum(t / attack, 1.0) * np.where(t > d, np.maximum(0.0, 1.0 - (t - d) / release), 1.0)
    return s * env / (3.0 * len(freqs))


def bass(f, d, decay=None, h2=0.45, h3=0.18):
    """Sine bass with two harmonics so it survives small phone speakers."""
    t = tt(d + 0.06)
    s = np.sin(TAU * f * t) + h2 * np.sin(TAU * 2 * f * t) + h3 * np.sin(TAU * 3 * f * t)
    if decay:
        s *= np.exp(-t / decay)
    env = np.minimum(t / 0.006, 1.0) * np.where(t > d, np.exp(-(t - d) / 0.025), 1.0)
    return fade(s * env, 0.001, 0.01)


def kick(d=0.34, f0=120.0, f1=47.0, sweep=0.07, decay=0.12, click=0.3, seed=0):
    """Sine sweep from f0 down to f1 with a few milliseconds of click on top."""
    rng = np.random.default_rng(seed)
    t = tt(d)
    f = f1 + (f0 - f1) * np.exp(-t / sweep)
    s = np.sin(TAU * np.cumsum(f) / SR) * np.exp(-t / decay)
    k = int(0.003 * SR)
    tick = shape(rng.standard_normal(k + 256), lowpass(6000, 2))[:k] * np.linspace(1.0, 0.0, k)
    s[:k] += click * tick
    return fade(s, 0.0005, 0.03)


def noise_hit(d, decay, lo, hi, seed, bursts=(), tail=0.0, tail_decay=0.06):
    """Band-limited noise burst; `bursts` adds early repeats (clap flam), `tail` a longer ring."""
    rng = np.random.default_rng(seed)
    t = tt(d)
    n = shape(rng.standard_normal(len(t)), bandpass(lo, hi))
    env = np.exp(-t / decay)
    for off in bursts:
        env += np.where(t >= off, np.exp(-(t - off) / 0.006), 0.0) * 0.7
    if tail:
        env += np.where(t >= 0.028, np.exp(-(t - 0.028) / tail_decay), 0.0) * tail
    return fade(n * env, 0.0005, 0.015)


def clap(seed=0, d=0.24):
    return noise_hit(d, 0.012, 900, 3600, seed, bursts=(0.010, 0.021), tail=0.6, tail_decay=0.06)


def hat(d, decay, seed=0, lo=4500, hi=11500):
    return noise_hit(d, decay, lo, hi, seed)


def snare(seed=0, d=0.22):
    t = tt(d)
    body = np.sin(TAU * (185.0 + 60.0 * np.exp(-t / 0.02)) * t) * np.exp(-t / 0.05)
    return 0.6 * body + 0.8 * noise_hit(d, 0.06, 1300, 4500, seed)


def snap(seed=0, d=0.10):
    return noise_hit(d, 0.012, 1800, 4200, seed, bursts=(0.006,), tail=0.3, tail_decay=0.02)


def shaker(seed=0, d=0.07):
    return fade(noise_hit(d, 0.02, 4500, 11000, seed), 0.004, 0.01)


def riser(d=2.0, seed=0):
    """Noise that climbs through four bands and swells, ending at the downbeat."""
    rng = np.random.default_rng(seed)
    t = tt(d)
    n = rng.standard_normal(len(t))
    out = np.zeros_like(t)
    bands = [(300, 900), (900, 2400), (2400, 6000), (6000, 14000)]
    for k, (lo, hi) in enumerate(bands):
        centre = (k + 0.5) / len(bands)
        weight = np.exp(-0.5 * ((t / d - centre) / 0.22) ** 2)
        out += shape(n, bandpass(lo, hi)) * weight
    return fade(out * (t / d) ** 2.2, 0.01, 0.01)


def crackle(d, seed, rate=14.0):
    """Vinyl-style crackle: sparse clicks plus a little hiss."""
    rng = np.random.default_rng(seed)
    n = int(d * SR)
    out = np.zeros(n)
    count = rng.poisson(rate * d)
    pos = rng.integers(0, n - 200, count)
    amp = rng.lognormal(-1.2, 0.7, count) * rng.choice([-1.0, 1.0], count)
    for p, a in zip(pos, amp):
        m = int(rng.integers(20, 90))
        out[p:p + m] += a * rng.standard_normal(m) * np.exp(-np.arange(m) / (m / 4.0))
    out = shape(out, bandpass(900, 7000))
    hiss = shape(rng.standard_normal(n), lowpass(5000, 1)) * 0.03
    return out * 0.5 + hiss


# ------------------------------------------------------------------------------ effects
def reverb_ir(rt60=1.4, pre=0.014, lo=250.0, hi=5200.0, seed=1):
    """Stereo impulse response: decaying noise, darkened, with a short pre-delay."""
    rng = np.random.default_rng(seed)
    n = int(SR * rt60 * 1.15)
    t = np.arange(n) / SR
    ir = rng.standard_normal((n, 2)) * np.exp(-6.91 * t / rt60)[:, None]
    for c in range(2):
        ir[:, c] = shape(ir[:, c], bandpass(lo, hi))
    ir = np.vstack([np.zeros((int(pre * SR), 2)), ir])
    return ir / np.sqrt((ir ** 2).sum(axis=0)).mean()


def convolve(x, ir):
    n = len(x) + len(ir) - 1
    nfft = 1 << (n - 1).bit_length()
    out = np.zeros((nfft, 2))
    for c in range(2):
        out[:, c] = np.fft.irfft(np.fft.rfft(x[:, c], nfft) * np.fft.rfft(ir[:, c], nfft), nfft)
    return out[:len(x)]


def pingpong(x, time, level=0.3, repeats=4, feedback=0.45, tone=3200.0):
    """Echoes that alternate right / left and get darker with each repeat (wet only)."""
    mono = x.mean(axis=1)
    wet = np.zeros_like(x)
    d = int(time * SR)
    g = level
    for k in range(1, repeats + 1):
        if k * d >= len(x):
            break
        echo = shape(mono[:len(x) - k * d], lowpass(tone / (1.0 + 0.25 * (k - 1)), 2))
        ch = (k + 1) % 2
        wet[k * d:, ch] += g * echo
        wet[k * d:, 1 - ch] += 0.25 * g * echo
        g *= feedback
    return wet


def pump(kick_times, depth=0.5, release=0.14):
    """Side-chain style gain curve: dips on every kick and recovers."""
    t = np.arange(N) / SR
    g = np.ones(N)
    for kt in kick_times:
        x = t - kt
        m = x >= 0
        g[m] = np.minimum(g[m], 1.0 - depth * np.exp(-x[m] / release))
    return g


def master(x, peak=0.80, hp=32.0, lp=None, fade_out=0.35, high_db=0.0, low_db=0.0, shelf_hz=1200.0):
    """Clean-up, tilt shelves, soft clip, fades and peak normalisation."""
    x = x[:N].copy()
    for c in range(2):
        x[:, c] = shape(x[:, c], highpass(hp, 2))
        if lp:
            x[:, c] = shape(x[:, c], lowpass(lp, 2))
        if high_db:
            x[:, c] = shape(x[:, c], shelf(shelf_hz, high_db, high=True))
        if low_db:
            x[:, c] = shape(x[:, c], shelf(180.0, low_db, high=False))
    x /= np.percentile(np.abs(x), 99.9) / 0.6
    x = np.tanh(x * 1.05)
    fi = int(0.003 * SR)
    x[:fi] *= np.linspace(0.0, 1.0, fi)[:, None]
    fo = int(fade_out * SR)
    x[-fo:] *= (np.linspace(1.0, 0.0, fo) ** 1.6)[:, None]
    return x * (peak / np.abs(x).max())


def db(x):
    return 20.0 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-12)


def finish(stems, stats=False, voice_cut=-3.0, mid_cut=0.0, **kw):
    """Sum the stems (name -> (signal, gain)), report levels, master.

    voice_cut / mid_cut are broad bell cuts (dB) around 2.5 kHz and 800 Hz: the two
    bands where the spoken voice needs the most room, and where small phone speakers
    would otherwise make the bed sound boxy.
    """
    mix = np.zeros((N, 2))
    for name, (sig, gain) in stems.items():
        mix += sig * gain
        if stats:
            print(f"    {name:7s} rms {db(sig * gain):6.1f} dBFS  peak {20 * np.log10(np.abs(sig * gain).max() + 1e-12):6.1f} dBFS")
    for c in range(2):
        if voice_cut:
            mix[:, c] = shape(mix[:, c], dip(2500.0, voice_cut))
        if mid_cut:
            mix[:, c] = shape(mix[:, c], dip(800.0, mid_cut, width=1.0))
    return master(mix, **kw)


# ------------------------------------------------------------------------------- tracks
def track_upbeat(stats=False):
    """~120 BPM (11 bars to the final hit), C major (C G Am F twice, then C F G into the last hit).
    Arpeggio, pumping pad and bass, four-on-the-floor."""
    rng = np.random.default_rng(101)
    chord = {"C": (36, (60, 64, 67)), "G": (43, (59, 62, 67)), "Am": (45, (57, 60, 64)), "F": (41, (57, 60, 65))}
    prog = ["C", "G", "Am", "F", "C", "G", "Am", "F", "C", "F", "G"]
    last = len(prog) - 1
    beat, bar = MUSIC_HIT / len(prog) / 4, MUSIC_HIT / len(prog)
    S = {k: Stem() for k in ("arp", "pad", "bass", "kick", "clap", "hat", "fx")}
    kicks = []
    for b, name in enumerate(prog):
        t0 = b * bar
        root, (r, th, fi) = chord[name]
        busy = 4 <= b < last                    # from 8.3 s: sixteenth-note arpeggio, one octave up
        S["pad"].add(t0, pad([hz(m) for m in (r, th, fi)], bar - 0.04, seed=b))
        for e in range(8):                      # off-beat eighth-note bass
            if b == last and e >= 6:
                break
            S["bass"].add(t0 + e * 0.25, bass(hz(root), 0.16, decay=0.20), 1.0 if e % 2 else 0.7)
        lift = 12 if busy else 0
        pat = [r, fi, r + 12, fi + 12, th + 12, fi, r + 12, fi + 12]
        steps, dt = (pat * 2, 0.125) if busy else (pat, 0.25)
        for s, m in enumerate(steps):
            v = (1.0 if s % (4 if busy else 2) == 0 else 0.66) * rng.uniform(0.9, 1.0)
            S["arp"].add(t0 + s * dt + rng.normal(0, 0.0015),
                         pluck(hz(m + lift), 0.45, decay=0.19), v, pan=0.4 if s % 2 else -0.4)
        for q in range(4):
            tq = t0 + q * beat
            if b == last and q == 3:              # a breath before the last hit
                continue
            S["kick"].add(tq, kick(seed=b * 4 + q))
            kicks.append(tq)
            if q in (1, 3) and b >= 1:
                S["clap"].add(tq, clap(seed=b * 4 + q), pan=0.08)
        for s in range(16 if busy else 8):
            if s % (4 if busy else 2) == 0:     # nothing on the beat itself
                continue
            strong = (not busy) or s % 4 == 2
            v = (0.9 if strong else 0.35) * rng.uniform(0.85, 1.0)
            S["hat"].add(t0 + s * dt, hat(0.06, 0.016, seed=b * 16 + s), v, pan=0.3 if strong else -0.3)
        if b % 2 == 1 and b < last - 1:
            S["hat"].add(t0 + 1.75, hat(0.26, 0.08, seed=70 + b, lo=3800), 0.7, pan=0.25)
    S["fx"].add(0.0, noise_hit(1.4, 0.38, 3500, 11000, seed=5))
    S["fx"].add(MUSIC_HIT - 2.0, riser(2.0, seed=6))
    # Final hit at MUSIC_HIT: C major, rolled upward, with kick, clap and a short crash.
    end = MUSIC_HIT
    S["kick"].add(end, kick(d=0.5, decay=0.20, seed=99))
    S["clap"].add(end, noise_hit(0.3, 0.02, 900, 3600, seed=98, bursts=(0.010, 0.021), tail=0.7, tail_decay=0.08))
    S["fx"].add(end, noise_hit(1.0, 0.28, 3500, 11000, seed=97))
    for k, m in enumerate((72, 76, 79, 84, 88)):
        S["arp"].add(end + 0.012 * k, pluck(hz(m), 1.0, decay=0.45, tilt=1.0), 0.9, pan=-0.4 + 0.2 * k)
    S["bass"].add(end, bass(hz(36), 0.8, decay=0.5))
    S["pad"].add(end, pad([hz(m) for m in (60, 64, 67)], 0.6, attack=0.01, release=0.35, seed=50))

    g = pump(kicks, depth=0.5, release=0.14)
    padb = S["pad"].out(hp=240.0) * g[:, None]
    bassb = S["bass"].out(hp=45.0) * (0.4 + 0.6 * g)[:, None]
    arp = S["arp"].out(hp=220.0)
    echo = pingpong(arp, 0.375, level=0.28, repeats=4, feedback=0.45)
    rev = convolve(arp + 0.9 * echo + 0.6 * padb + 0.5 * S["clap"].out() + 0.5 * S["fx"].out(),
                   reverb_ir(1.3, seed=11))
    return finish({
        "arp": (arp + echo, 0.46),
        "pad": (padb, 0.50),
        "bass": (bassb, 0.52),
        "kick": (S["kick"].out(), 0.68),
        "clap": (S["clap"].out(), 0.42),
        "hat": (S["hat"].out(), 0.25),
        "fx": (S["fx"].out(), 0.14),
        "reverb": (rev, 0.08),
    }, stats=stats, lp=15000.0, high_db=4.0, mid_cut=-4.0, fade_out=0.30)


def track_lofi(stats=False):
    """~87 BPM (8 bars to the final chord), C major (Fmaj7 Em7 Dm7 Cmaj7, then Fmaj7 Em7 Dm7 G7sus).
    Electric piano, swung drums, crackle."""
    rng = np.random.default_rng(202)
    prog = ["Fmaj7", "Em7", "Dm7", "Cmaj7", "Fmaj7", "Em7", "Dm7", "G7sus"]
    beat, bar = MUSIC_HIT / len(prog) / 4, MUSIC_HIT / len(prog)
    swing = 0.085                           # off-beat eighths land late by ~60 ms

    def at(b, pos):
        """Bar index + position in beats -> seconds, with swing on the off-beats."""
        whole = int(np.floor(pos + 1e-9))
        frac = pos - whole
        if abs(frac - 0.5) < 1e-6:
            frac += swing
        elif abs(frac - 0.25) < 1e-6 or abs(frac - 0.75) < 1e-6:
            frac += swing * 0.5
        return b * bar + (whole + frac) * beat

    voicing = {"Fmaj7": (41, (53, 60, 64, 69)), "Em7": (40, (52, 59, 62, 67)), "Dm7": (38, (50, 57, 60, 65)),
               "Cmaj7": (36, (48, 55, 59, 64)), "G7sus": (43, (55, 60, 62, 65))}
    melody = [
        [(1.0, 81, .8), (1.5, 84, .7), (2.5, 88, .9)],
        [(1.0, 86, .8), (2.0, 83, .7), (3.0, 79, .7)],
        [(0.5, 77, .6), (1.5, 81, .8), (2.5, 84, .8)],
        [(1.0, 83, .8), (2.5, 79, .7), (3.5, 76, .7)],
        [(1.0, 81, .8), (1.5, 84, .7), (2.5, 88, .8), (3.5, 86, .7)],
        [(0.5, 86, .7), (1.5, 84, .7), (2.5, 81, .7), (3.5, 79, .7)],
        [(0.5, 77, .6), (1.5, 81, .8), (2.5, 84, .8)],
        [(0.5, 83, .7), (1.5, 86, .8), (2.5, 88, .7), (3.5, 86, .6)],
    ]
    S = {k: Stem() for k in ("keys", "mel", "bass", "kick", "snare", "hat")}
    for b, name in enumerate(prog):
        root, notes = voicing[name]
        for pos, vel, dur in ((0.0, 1.0, 1.35), (1.5, 0.72, 1.45), (3.5, 0.55, 0.5)):   # strummed chords
            for k, m in enumerate(notes):
                S["keys"].add(at(b, pos) + 0.013 * k, keys(hz(m), dur * beat, vel * rng.uniform(0.92, 1.0)),
                              pan=-0.25 + 0.17 * k)
        for pos, m, vel in melody[b]:
            S["mel"].add(at(b, pos) + rng.normal(0, 0.003), bell(hz(m), 1.3, decay=0.50, upper=0.70), vel, pan=0.2)
        for pos, m, dur in ((0.0, root, 1.4), (2.5, root, 0.45), (3.5, root + 7, 0.45)):
            S["bass"].add(at(b, pos), bass(hz(m), dur * beat, h2=0.6, h3=0.25))
        for pos, vel in ((0.0, 1.0), (2.0, 0.9)) + (((2.5, 0.45),) if b % 2 else ()):
            S["kick"].add(at(b, pos), kick(d=0.30, f0=100, f1=48, decay=0.10, click=0.15, seed=b * 8 + int(pos * 2)), vel)
        for pos, vel in ((1.0, 0.9), (3.0, 0.85)) + (((3.75, 0.3),) if b in (1, 5) else ()):
            S["snare"].add(at(b, pos), snare(seed=b * 8 + int(pos * 4)), vel, pan=-0.05)
        accents = (0.7, 1.0, 0.6, 0.9, 0.7, 1.0, 0.6, 0.9)
        for e in range(8):
            S["hat"].add(at(b, e * 0.5), hat(0.07, 0.02, seed=b * 16 + e, lo=3200, hi=9000),
                         accents[e] * rng.uniform(0.85, 1.0), pan=0.25)
        for pos in (0.75, 2.75):
            S["hat"].add(at(b, pos), hat(0.05, 0.012, seed=500 + b * 16 + int(pos * 4), lo=3200, hi=9000), 0.3, pan=0.25)
    # Final chord at MUSIC_HIT: Cmaj9 rolled upward, with the bass and a soft kick.
    for k, m in enumerate((48, 55, 59, 62, 64)):
        S["keys"].add(MUSIC_HIT + 0.03 * k, keys(hz(m), 0.9, 0.9), pan=-0.3 + 0.15 * k)
    for k, m in enumerate((72, 76, 79, 83, 86)):
        S["mel"].add(MUSIC_HIT + 0.06 * k, bell(hz(m), 1.0, decay=0.45), 0.8, pan=0.2)
    S["bass"].add(MUSIC_HIT, bass(hz(36), 0.9, h2=0.6, h3=0.25))
    S["kick"].add(MUSIC_HIT, kick(d=0.36, f0=100, f1=48, decay=0.14, click=0.15, seed=99))
    S["snare"].add(MUSIC_HIT, snare(seed=98), 0.5)

    t = np.arange(N) / SR
    trem = 0.16 * np.sin(TAU * 4.3 * t)                 # slow stereo tremolo on the keys
    keysb = S["keys"].out(hp=150.0)
    keysb[:, 0] *= 1.0 + trem
    keysb[:, 1] *= 1.0 - trem
    mel = S["mel"].out()
    drums = 0.80 * S["kick"].out() + 1.50 * S["snare"].out() + 0.45 * S["hat"].out()
    for c in range(2):
        drums[:, c] = shape(drums[:, c], lowpass(7500, 2))
    drums = np.tanh(drums * 1.6) / 1.6                  # gentle tape-like saturation
    crack = crackle(DUR, seed=7)
    crackle_st = np.column_stack([crack, np.roll(crack, 37)])
    rev = convolve(0.8 * keysb + mel + 0.12 * drums, reverb_ir(1.5, pre=0.02, lo=300, hi=3800, seed=21))
    return finish({
        "keys": (keysb, 0.40),
        "mel": (mel, 0.30),
        "bass": (S["bass"].out(hp=45.0), 0.36),
        "drums": (drums, 0.95),
        "crackle": (crackle_st, 0.07),
        "reverb": (rev, 0.10),
    }, stats=stats, lp=11000.0, hp=38.0, high_db=2.0, mid_cut=-3.0)


def track_playful(stats=False):
    """~109 BPM (10 bars to the final hit), D major (D Bm G A twice, then G A into the last hit).
    Marimba arpeggio, bouncy bass, shaker."""
    rng = np.random.default_rng(303)
    chord = {"D": (38, (62, 66, 69)), "Bm": (47, (62, 66, 71)), "G": (43, (62, 67, 71)), "A": (45, (61, 64, 69))}
    prog = ["D", "Bm", "G", "A", "D", "Bm", "G", "A", "G", "A"]
    beat, bar = MUSIC_HIT / len(prog) / 4, MUSIC_HIT / len(prog)
    melody = [
        [(0.0, 90, .8), (1.0, 93, .8), (1.5, 95, .9), (2.5, 93, .7)],
        [(0.0, 90, .8), (1.0, 88, .7), (2.0, 86, .8)],
        [(0.0, 83, .7), (1.0, 86, .8), (1.5, 88, .8), (2.5, 86, .7)],
        [(0.5, 88, .7), (1.5, 90, .8), (2.5, 88, .7), (3.0, 85, .7)],
        [(0.0, 90, .8), (1.0, 93, .8), (1.5, 95, .9), (2.5, 98, .8)],
        [(0.0, 95, .8), (1.0, 93, .7), (2.0, 90, .8)],
        [(0.0, 91, .8), (1.0, 95, .8), (1.5, 98, .9), (2.5, 95, .7)],
        [(0.5, 93, .8), (1.5, 97, .8), (2.5, 93, .7), (3.0, 88, .7)],
        [(0.0, 83, .7), (1.0, 86, .8), (1.5, 88, .8), (2.5, 86, .7)],
        [(0.0, 85, .7), (1.0, 88, .8), (1.5, 93, .9), (2.5, 97, .8), (3.0, 93, .8), (3.5, 97, .9)],
    ]
    S = {k: Stem() for k in ("mar", "mel", "bass", "kick", "snap", "shaker", "tamb", "clap")}
    for b, name in enumerate(prog):
        t0 = b * bar
        root, (a, th, c) = chord[name]
        pat = [a, c, a + 12, th + 12, c, a + 12, th + 12, c]
        acc = (1.0, 0.6, 0.8, 0.9, 0.6, 0.8, 0.9, 0.6)
        for e, m in enumerate(pat):
            S["mar"].add(t0 + e * beat / 2 + rng.normal(0, 0.0015), marimba(hz(m)), acc[e] * rng.uniform(0.92, 1.0),
                         pan=0.35 if e % 2 else -0.35)
        for pos, m, vel in melody[b]:
            S["mel"].add(t0 + pos * beat + rng.normal(0, 0.003), bell(hz(m), 1.1, decay=0.40), vel, pan=0.15)
        for pos, m, dur in ((0.0, root, 0.6), (1.5, root, 0.35), (2.5, root + 7, 0.35)):
            S["bass"].add(t0 + pos * beat, bass(hz(m), dur * beat, decay=0.25, h2=0.5, h3=0.22))
        for pos, vel in ((0.0, 1.0), (2.0, 0.85)) + (((2.5, 0.5),) if b in (3, 7) else ()):
            S["kick"].add(t0 + pos * beat, kick(d=0.30, f0=110, f1=50, decay=0.10, click=0.2, seed=b * 8 + int(pos * 2)), vel)
        for pos, vel in ((1.0, 0.9), (3.0, 0.85)) + (((3.5, 0.4),) if b % 2 else ()):
            S["snap"].add(t0 + pos * beat, snap(seed=b * 8 + int(pos * 4)), vel, pan=-0.1)
        if b >= 2:
            for s in range(16):
                v = (0.55, 0.28, 0.8, 0.28)[s % 4] * rng.uniform(0.8, 1.0)
                S["shaker"].add(t0 + s * beat / 4, shaker(seed=b * 16 + s), v, pan=0.3)
        if b >= 4:
            for e in range(4):
                S["tamb"].add(t0 + (e + 0.5) * beat, hat(0.09, 0.035, seed=900 + b * 4 + e, lo=5000, hi=12000), 0.6, pan=-0.3)
        if b == len(prog) - 1:
            for pos, vel in ((3.0, 0.7), (3.5, 0.85)):
                S["clap"].add(t0 + pos * beat, clap(seed=40 + int(pos * 2)), vel)
    # Final hit at MUSIC_HIT: D major, rolled, with kick and snap.
    for k, m in enumerate((62, 66, 69, 74)):
        S["mar"].add(MUSIC_HIT + 0.02 * k, marimba(hz(m), 1.0, decay=0.45), 0.95, pan=-0.3 + 0.2 * k)
    for k, m in enumerate((74, 78, 81, 86)):
        S["mel"].add(MUSIC_HIT + 0.05 * k, bell(hz(m), 1.0, decay=0.45), 0.8, pan=0.15)
    S["bass"].add(MUSIC_HIT, bass(hz(38), 0.8, decay=0.5, h2=0.5, h3=0.22))
    S["kick"].add(MUSIC_HIT, kick(d=0.4, f0=110, f1=50, decay=0.16, click=0.2, seed=99))
    S["snap"].add(MUSIC_HIT, snap(seed=98))

    mar, mel = S["mar"].out(hp=200.0), S["mel"].out()
    rev = convolve(mar + 0.9 * mel + 0.5 * S["snap"].out() + 0.4 * S["clap"].out(), reverb_ir(1.1, lo=300, hi=6000, seed=31))
    return finish({
        "marimba": (mar, 0.38),
        "mel": (mel, 0.12),
        "bass": (S["bass"].out(hp=45.0), 0.46),
        "kick": (S["kick"].out(), 0.62),
        "snap": (S["snap"].out(), 0.46),
        "shaker": (S["shaker"].out(), 0.22),
        "tamb": (S["tamb"].out(), 0.18),
        "clap": (S["clap"].out(), 0.34),
        "reverb": (rev, 0.08),
    }, stats=stats, lp=15000.0, hp=35.0, high_db=1.5, voice_cut=-2.0, mid_cut=-4.0)


TRACKS = {1: ("track1_upbeat.wav", track_upbeat), 2: ("track2_lofi.wav", track_lofi), 3: ("track3_playful.wav", track_playful)}


def write_wav(path, x):
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).round().astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(pcm.tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--track", type=int, choices=[1, 2, 3], action="append", help="render only this track (repeatable)")
    ap.add_argument("--stats", action="store_true", help="print the level of every stem")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for k in args.track or [1, 2, 3]:
        name, fn = TRACKS[k]
        print(f"track {k}: {name}")
        x = fn(stats=args.stats)
        write_wav(OUT / name, x)
        print(f"  wrote assets/music/{name}: {len(x) / SR:.1f}s  peak {20 * np.log10(np.abs(x).max()):.2f} dBFS  "
              f"rms {db(x):.2f} dBFS  last 50 ms rms {db(x[-int(0.05 * SR):]):.1f} dBFS")


if __name__ == "__main__":
    main()
