"""Add the six TTS lines (voice-02) and an optional music bed to the 100-taka draft.

The picture is copied bit-for-bit from outputs/short_100taka_draft.mp4; only an
audio track is added. Nothing here is published.

    .venv/bin/python motion_graphics_poc/mix_100taka_tts.py                    # voice only
    .venv/bin/python motion_graphics_poc/mix_100taka_tts.py --previews         # all three tracks
    .venv/bin/python motion_graphics_poc/mix_100taka_tts.py --music assets/music/track2_lofi.wav

Inputs : outputs/tts100_hook_q.mp3, tts100_hook_twist.mp3, tts100_line4.mp3,
         tts100_boost_pick.mp3, tts100_boost_calc.mp3, tts100_line7.mp3   (TTS, voice-02)
         outputs/short_100taka_draft.mp4                 (21.4 s, no audio)
         assets/music/track*.wav                         (make_music.py, optional)

The files tts100_line1.mp3, tts100_line2.mp3, tts100_line3.mp3, tts100_line5.mp3 and
tts100_line6.mp3 belong to earlier cuts and are not used any more.

Where each line starts and how long every scene is comes from timeline.py, which the
renderer uses as well. MAX_PAUSE gives the longest pause kept inside each line; a longer
one is shortened, so the voice stays tight without changing its speed.
Outputs: outputs/short_100taka_voice.mp4                 (voice only, gitignored)
         outputs/short_100taka_music.mp4                 (voice + the --music file)
         outputs/short_100taka_music{1,2,3}.mp4          (--previews, voice + track)
         outputs/short_100taka_music{1,2,3}_only.mp4     (--previews, track alone at -16 LUFS)

The voice stays at -14 LUFS. The music is levelled by measurement, not by ear:
it sits MUSIC_SPEECH_DB below the voice while someone is speaking and rises to
MUSIC_GAP_DB below it in the pauses and for the closing chord.
"""
import argparse
import subprocess
import wave
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from timeline import DURATION, MAX_PAUSE, MUSIC_HIT, VOICE_START

FF = imageio_ffmpeg.get_ffmpeg_exe()
SR = 44100
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
TMP = Path("/tmp/tts100_build")
TMP.mkdir(exist_ok=True)

SOURCE = OUT / "short_100taka_draft.mp4"

# The six lines of the twenty-sixth pass, in the order of timeline.VOICE_START.
VOICE_FILES = ("tts100_hook_q.mp3", "tts100_hook_twist.mp3", "tts100_line4.mp3",
               "tts100_boost_pick.mp3", "tts100_boost_calc.mp3", "tts100_line7.mp3")

PAD = 0.03           # audio kept before/after each voiced span
MIN_GAP = 0.10       # the shortest pause allowed between two lines (the hook's question and twist)
VOICE_MONO_LUFS = -17.0   # equals -14 LUFS once the mono voice sits in both channels
MIX_LUFS = -14.0
CEILING = 0.89            # about -1 dBFS

# Music bed, in dB relative to the voice (-14 LUFS).
MUSIC_SPEECH_DB = -13.0   # under speech: about -27 LUFS
MUSIC_GAP_DB = -6.0       # pauses and the closing chord: about -20 LUFS
ALONE_LUFS = -16.0        # level of the music-only audition files (no ducking, no limiting needed)
DUCK_ATTACK = 0.12        # seconds of fade-down before a line starts
DUCK_RELEASE = 0.25       # seconds of fade-up after a line ends
END_EARLY = 0.18          # the last line is released this much earlier, so the closing chord (MUSIC_HIT) lands unducked
TRACKS = {1: "track1_upbeat.wav", 2: "track2_lofi.wav", 3: "track3_playful.wav"}


def decode(path, ch=1):
    p = subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-i", str(path), "-f", "f32le",
                        "-ac", str(ch), "-ar", str(SR), "-"], capture_output=True, check=True)
    a = np.frombuffer(p.stdout, dtype="<f4")
    return a.reshape(-1, ch).copy() if ch > 1 else a.copy()


def ff_filter(x, af, ch):
    """Run a float32 block through one ffmpeg audio filter chain."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    p = subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-f", "f32le", "-ar", str(SR),
                        "-ac", str(ch), "-i", "-", "-af", af, "-f", "f32le", "-ar", str(SR),
                        "-ac", str(ch), "-"], input=x.tobytes(), capture_output=True, check=True)
    a = np.frombuffer(p.stdout, dtype="<f4")
    return a.reshape(-1, ch).copy() if ch > 1 else a.copy()


def write_wav16(path, x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(pcm.shape[1])
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(pcm.tobytes())


def write_wav32(path, x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-y", "-f", "f32le", "-ar", str(SR),
                    "-ac", str(x.shape[1]), "-i", "-", "-c:a", "pcm_f32le", str(path)],
                   input=x.tobytes(), check=True)


def loudness(path):
    p = subprocess.run([FF, "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128=peak=true",
                        "-f", "null", "-"], capture_output=True, text=True)
    integrated = peak = None
    for line in p.stderr.splitlines():
        line = line.strip()
        if line.startswith("I:"):
            integrated = float(line.split()[1])
        elif line.startswith("Peak:"):
            peak = float(line.split()[1])
    return integrated, peak


def trim(x, thr_db=-42.0, pad=PAD):
    """Cut leading and trailing silence; keep `pad` seconds on each side."""
    hop = SR // 100
    n = len(x) // hop
    rms = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(axis=1))
    idx = np.where(rms > 10 ** (thr_db / 20))[0]
    if len(idx) == 0:
        return x
    a = max(0, int(idx[0]) * hop - int(pad * SR))
    b = min(len(x), (int(idx[-1]) + 1) * hop + int(pad * SR))
    return x[a:b]


def tighten(x, max_gap=0.20, thr_db=-42.0):
    """Shorten pauses inside a line that are longer than `max_gap` to `max_gap`.

    The cut is made in the middle of the silence, with a 3 ms fade on both sides of the joint.
    """
    hop = SR // 100
    n = len(x) // hop
    rms = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(axis=1))
    loud = rms > 10 ** (thr_db / 20)
    out, pos, removed = [], 0, 0.0
    i = 0
    while i < n:
        if loud[i]:
            i += 1
            continue
        j = i
        while j < n and not loud[j]:
            j += 1
        gap = (j - i) * hop / SR
        if i > 0 and j < n and gap > max_gap:           # a pause between words, not at the ends
            a = i * hop + int(max_gap * SR / 2)
            b = j * hop - int(max_gap * SR / 2)
            out.append(x[pos:a])
            pos = b
            removed += (b - a) / SR
        i = j
    out.append(x[pos:])
    if len(out) == 1:
        return x
    k = int(SR * 0.003)
    ramp = np.linspace(0.0, 1.0, k, dtype=np.float32)
    for n, seg in enumerate(out):
        seg = seg.copy()
        if n > 0:
            seg[:k] *= ramp
        if n < len(out) - 1:
            seg[-k:] *= ramp[::-1]
        out[n] = seg
    return np.concatenate(out)


def dbfs(x):
    return 20.0 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-12)


def build_voice(n):
    """Place the six TTS lines (trimmed, long inner pauses tightened).

    Returns (mono voice at -17 LUFS, [(start, end), ...]).
    """
    voice = np.zeros(n, dtype=np.float32)
    place = []
    for i, start in enumerate(VOICE_START, 1):
        max_pause = MAX_PAUSE[i - 1] if isinstance(MAX_PAUSE, (tuple, list)) else MAX_PAUSE
        clip = tighten(trim(decode(OUT / VOICE_FILES[i - 1])), max_gap=max_pause)
        a = int(start * SR)
        b = a + len(clip)
        if place and a / SR - place[-1][1] < MIN_GAP:
            raise SystemExit(f"line {i} starts {a / SR - place[-1][1]:.2f}s after line {i - 1} ends "
                             f"(at least {MIN_GAP}s needed)")
        if b > n:
            raise SystemExit(f"line {i} runs past the end of the video ({b / SR:.2f}s > {n / SR:.2f}s)")
        voice[a:b] += clip
        place.append((a / SR, b / SR))
        gap = f" | pause before {a / SR - place[-2][1]:.2f}s" if len(place) > 1 else ""
        print(f"line{i}: voice {a / SR:5.2f}-{b / SR:5.2f}s ({len(clip) / SR:.2f}s){gap}")
    if place[-1][1] > MUSIC_HIT:
        raise SystemExit(f"the last line ends at {place[-1][1]:.2f}s, after the final music hit ({MUSIC_HIT}s)")

    # Voice: level to target, tame peaks, remove rumble.
    write_wav32(TMP / "voice_raw.wav", voice)
    i_raw, tp_raw = loudness(TMP / "voice_raw.wav")
    gain = VOICE_MONO_LUFS - i_raw
    voice = ff_filter(voice, f"highpass=f=60,volume={gain:.2f}dB,"
                              f"alimiter=limit=0.84:level=0:attack=4:release=60", 1)
    print(f"\nvoice: I={i_raw} LUFS peak={tp_raw} dBFS -> gain {gain:+.2f} dB, limited at -1.5 dBFS")
    write_wav32(TMP / "stem_voice.wav", voice)
    return voice, place


def duck_curve(n, place, speech_db=MUSIC_SPEECH_DB, gap_db=MUSIC_GAP_DB):
    """Music gain over time: gap_db in the pauses, speech_db under each line."""
    t = np.arange(n) / SR
    w = np.zeros(n)
    for k, (a, b) in enumerate(place):
        if k == len(place) - 1:      # let the closing chord (MUSIC_HIT) land unducked
            b = min(b - END_EARLY, MUSIC_HIT - DUCK_RELEASE)
        up = np.clip((t - (a - DUCK_ATTACK)) / DUCK_ATTACK, 0.0, 1.0)
        down = np.clip(1.0 - (t - b) / DUCK_RELEASE, 0.0, 1.0)
        w = np.maximum(w, np.minimum(up, down))
    w = 0.5 - 0.5 * np.cos(np.pi * w)                       # smooth the corners
    return (10.0 ** ((gap_db + (speech_db - gap_db) * w) / 20.0)).astype(np.float32)


def build_music(path, n, place, duck=True, speech_db=MUSIC_SPEECH_DB, gap_db=MUSIC_GAP_DB):
    """Load a music file, level it to gap_db below the voice, duck it to speech_db under speech."""
    music = decode(path, ch=2)
    if len(music) < n:
        music = np.vstack([music, np.zeros((n - len(music), 2), np.float32)])
    music = music[:n]
    write_wav32(TMP / "music_raw.wav", music)
    i_raw, _ = loudness(TMP / "music_raw.wav")
    target = MIX_LUFS + gap_db
    music = music * np.float32(10.0 ** ((target - i_raw) / 20.0))
    if not duck:
        return music
    music = music * duck_curve(n, place, speech_db, gap_db)[:, None]
    speaking = np.zeros(n, dtype=bool)
    for a, b in place:
        speaking[int(a * SR):int(b * SR)] = True
    write_wav32(TMP / f"stem_{path.stem}.wav", music)
    print(f"music {path.name}: I={i_raw} LUFS -> gain {target - i_raw:+.2f} dB; "
          f"under speech {dbfs(music[speaking]):.1f} dBFS rms, in pauses {dbfs(music[~speaking]):.1f} dBFS rms")
    return music


def write_mix(voice, music, target, label, lufs=MIX_LUFS):
    """Mix, normalise to `lufs`, limit, and mux with the untouched picture."""
    target = Path(target).resolve()
    mix = np.repeat(voice[:, None], 2, axis=1) if voice is not None else np.zeros_like(music)
    if music is not None:
        mix = mix + music
    write_wav32(TMP / "mix_raw.wav", mix)
    i_mix, tp_mix = loudness(TMP / "mix_raw.wav")
    final_gain = lufs - i_mix
    final = ff_filter(mix, f"volume={final_gain:.2f}dB,alimiter=limit={CEILING}:level=0:attack=4:release=60", 2)
    write_wav16(TMP / "mix.wav", final)
    i_fin, tp_fin = loudness(TMP / "mix.wav")
    print(f"{label}: raw I={i_mix} LUFS peak={tp_mix} dBFS -> gain {final_gain:+.2f} dB; "
          f"final I={i_fin} LUFS peak={tp_fin} dBFS")

    subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-y", "-i", str(SOURCE), "-i", str(TMP / "mix.wav"),
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
                    "-ar", str(SR), "-t", str(DURATION), "-movflags", "+faststart", str(target)], check=True)
    print(f"wrote {target.relative_to(ROOT)} ({target.stat().st_size:,} bytes)")

    def video_md5(path):
        r = subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-i", str(path), "-map", "0:v",
                            "-c", "copy", "-f", "md5", "-"], capture_output=True, text=True)
        return r.stdout.strip()

    if video_md5(SOURCE) != video_md5(target):
        raise SystemExit("video stream changed")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--music", type=Path, default=None, help="music bed (WAV/MP3) to mix under the voice")
    ap.add_argument("--output", type=Path, default=None, help="output MP4 (default depends on the mode)")
    ap.add_argument("--music-only", action="store_true", help="with --music: write the music without the voice")
    ap.add_argument("--speech-db", type=float, default=MUSIC_SPEECH_DB,
                    help="music level under speech, dB relative to the voice (default %(default)s)")
    ap.add_argument("--gap-db", type=float, default=MUSIC_GAP_DB,
                    help="music level in the pauses and at the end, dB relative to the voice (default %(default)s)")
    ap.add_argument("--previews", action="store_true",
                    help="write voice+music and music-only previews for the three tracks in assets/music")
    args = ap.parse_args()

    levels = {"speech_db": args.speech_db, "gap_db": args.gap_db}
    n = int(SR * DURATION)
    voice, place = build_voice(n)
    print(f"voice level: {dbfs(voice):.1f} dBFS rms (mono, both channels -> -14 LUFS)")

    if args.previews:
        for k, name in TRACKS.items():
            music = build_music(ROOT / "assets" / "music" / name, n, place, **levels)
            write_mix(voice, music, OUT / f"short_100taka_music{k}.mp4", f"track {k} + voice")
            alone = build_music(ROOT / "assets" / "music" / name, n, place, duck=False, **levels)
            write_mix(None, alone, OUT / f"short_100taka_music{k}_only.mp4", f"track {k} alone", lufs=ALONE_LUFS)
        return

    if args.music is None:
        write_mix(voice, None, args.output or OUT / "short_100taka_voice.mp4", "voice only")
        return

    music = build_music(args.music.resolve(), n, place, duck=not args.music_only, **levels)
    default = OUT / ("short_100taka_music_only.mp4" if args.music_only else "short_100taka_music.mp4")
    write_mix(None if args.music_only else voice, music, args.output or default,
              "music only" if args.music_only else "voice + music",
              lufs=ALONE_LUFS if args.music_only else MIX_LUFS)


if __name__ == "__main__":
    main()
