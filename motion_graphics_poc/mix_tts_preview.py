#!/usr/bin/env python3
"""Viewing-only preview: fit the five TTS lines into the existing 13 s short.

The picture is copied bit-for-bit from rohan_shorts_aligned_no_voice.mp4; only the
audio track is replaced (voice + lowered music bed). Nothing here is published.

    .venv/bin/python motion_graphics_poc/mix_tts_preview.py

Inputs : outputs/tts_line1.wav ... tts_line5.wav   (24 kHz mono TTS, voice-00)
Output : outputs/short_tts_preview.mp4             (gitignored)
"""
import subprocess
import wave
from pathlib import Path

import imageio_ffmpeg
import numpy as np

FF = imageio_ffmpeg.get_ffmpeg_exe()
SR = 44100
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
TMP = Path("/tmp/tts_build")
TMP.mkdir(exist_ok=True)

SOURCE = ROOT / "rohan_shorts_aligned_no_voice.mp4"
TARGET = OUT / "short_tts_preview.mp4"
DURATION = 13.0

FACTOR = 1.26        # uniform tempo; the TTS is ~25 % slower than the 13 s timeline
START = 0.04         # lead-in so the first syllable is not cut on playback start
GAP = 0.12           # pause between lines
PAUSE_CAP = 0.16     # comma/colon pauses longer than this are shortened to this
PAD = 0.03           # audio kept before/after each voiced span
VOICE_MONO_LUFS = -17.0   # equals -14 LUFS once the mono voice sits in both channels
MUSIC_ATT_DB = -15.0      # music bed about 12 dB under the voice
MIX_LUFS = -14.0
CEILING = 0.89            # about -1 dBFS
CAPTION_CUES = [(0.00, 2.28), (2.28, 4.42), (4.42, 8.45), (8.45, 10.72), (10.72, 12.55)]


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


def tighten(x, cap=PAUSE_CAP, thr_db=-42.0, pad=PAD):
    """Trim lead/trail silence and shorten long internal pauses to `cap` seconds."""
    hop = SR // 100
    n = len(x) // hop
    rms = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(axis=1))
    voiced = rms > 10 ** (thr_db / 20)
    idx = np.where(voiced)[0]
    if len(idx) == 0:
        return x
    s, e = int(idx[0]), int(idx[-1])
    runs, i = [], s
    while i <= e:
        v = bool(voiced[i])
        j = i
        while j <= e and bool(voiced[j]) == v:
            j += 1
        runs.append((v, i, j))
        i = j
    out = [x[max(0, s * hop - int(pad * SR)): s * hop]]
    for v, a, b in runs:
        seg = x[a * hop: b * hop]
        if v:
            out.append(seg)
        else:
            keep = int(cap * SR)
            if len(seg) <= keep:
                out.append(seg)
            else:
                h = keep // 2
                out.append(seg[:h])
                out.append(seg[len(seg) - h:])
    tail = (e + 1) * hop
    out.append(x[tail: min(len(x), tail + int(pad * SR))])
    return np.concatenate(out)


def main():
    clips = []
    for i in range(1, 6):
        raw = decode(OUT / f"tts_line{i}.wav")
        tight = tighten(raw)
        fast = ff_filter(tight, f"atempo={FACTOR}", 1)
        clips.append(fast)
        print(f"line{i}: raw {len(raw)/SR:.2f}s -> tightened {len(tight)/SR:.2f}s -> x{FACTOR} {len(fast)/SR:.2f}s")

    n = int(SR * DURATION)
    voice = np.zeros(n, dtype=np.float32)
    place, t = [], START
    for i, c in enumerate(clips):
        a = int(t * SR)
        b = a + len(c)
        if b > len(voice):
            raise SystemExit(f"line {i+1} runs past the end of the video")
        voice[a:b] += c
        place.append((t, b / SR))
        t = b / SR + GAP
    print()
    for i, ((a, b), (ca, cb)) in enumerate(zip(place, CAPTION_CUES), 1):
        print(f"line{i}: voice {a:5.2f}-{b:5.2f}s | caption {ca:5.2f}-{cb:5.2f}s | start {a-ca:+.2f}s end {b-cb:+.2f}s")

    # Voice: level to target, tame peaks, remove rumble.
    write_wav32(TMP / "voice_raw.wav", voice)
    i_raw, tp_raw = loudness(TMP / "voice_raw.wav")
    gain = VOICE_MONO_LUFS - i_raw
    voice = ff_filter(voice, f"highpass=f=60,volume={gain:.2f}dB,"
                              f"alimiter=limit=0.84:level=0:attack=4:release=60", 1)
    print(f"\nvoice: I={i_raw} LUFS peak={tp_raw} dBFS -> gain {gain:+.2f} dB, limited at -1.5 dBFS")

    # Music bed from the existing render.
    music = decode(SOURCE, ch=2)
    if len(music) >= n:
        music = music[:n]
    else:
        music = np.vstack([music, np.zeros((n - len(music), 2), np.float32)])
    mix = music * 10 ** (MUSIC_ATT_DB / 20) + voice[:, None]

    write_wav32(TMP / "mix_raw.wav", mix)
    i_mix, tp_mix = loudness(TMP / "mix_raw.wav")
    final_gain = MIX_LUFS - i_mix
    final = ff_filter(mix, f"volume={final_gain:.2f}dB,alimiter=limit={CEILING}:level=0:attack=4:release=60", 2)
    write_wav16(TMP / "mix.wav", final)
    i_fin, tp_fin = loudness(TMP / "mix.wav")
    print(f"mix: I={i_mix} LUFS peak={tp_mix} dBFS -> gain {final_gain:+.2f} dB")
    print(f"final audio: I={i_fin} LUFS peak={tp_fin} dBFS")

    subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-y", "-i", str(SOURCE), "-i", str(TMP / "mix.wav"),
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
                    "-ar", str(SR), "-t", str(DURATION), "-movflags", "+faststart", str(TARGET)], check=True)
    print(f"\nwrote {TARGET.relative_to(ROOT)} ({TARGET.stat().st_size:,} bytes)")

    def video_md5(path):
        r = subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-i", str(path), "-map", "0:v",
                            "-c", "copy", "-f", "md5", "-"], capture_output=True, text=True)
        return r.stdout.strip()

    same = video_md5(SOURCE) == video_md5(TARGET)
    print(f"picture identical to source: {same}")
    if not same:
        raise SystemExit("video stream changed")

    # Envelope plot: voice (green) and music bed (blue) against the caption cuts (red).
    from PIL import Image, ImageDraw
    W, H = 1300, 420
    img = Image.new("RGB", (W, H), (12, 16, 24))
    d = ImageDraw.Draw(img)

    def env(x, step=441):
        k = len(x) // step
        return np.abs(x[:k * step]).reshape(k, step).max(axis=1)

    ev, em = env(final[:, 0] - music[:, 0] * 10 ** ((MUSIC_ATT_DB + final_gain) / 20)), env(final[:, 0])
    for a, _ in CAPTION_CUES:
        d.line((a * 100, 0, a * 100, H), fill=(255, 70, 70), width=1)
    for i, (a, _) in enumerate(place, 1):
        d.text((a * 100 + 4, 6), f"L{i}", fill=(255, 220, 90))
    for k, v in enumerate(ev):   # 100 envelope points per second -> 100 px per second
        d.line((k, 200 - v * 150, k, 200 + v * 150), fill=(120, 230, 120))
    for k, v in enumerate(em):
        d.line((k, 400 - v * 150, k, 400 + v * 150), fill=(90, 150, 255))
    d.text((6, 190), "voice", fill=(120, 230, 120))
    d.text((6, 390), "final mix", fill=(90, 150, 255))
    for s in range(14):
        d.text((s * 100 + 2, H - 14), str(s), fill=(160, 170, 185))
    img.save(TMP / "envelope.png")
    print(f"envelope plot: {TMP / 'envelope.png'}")


if __name__ == "__main__":
    main()
