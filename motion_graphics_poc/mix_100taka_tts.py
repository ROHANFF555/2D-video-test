#!/usr/bin/env python3
"""Add the five TTS lines (voice-01) to the 100-taka draft.

The picture is copied bit-for-bit from outputs/short_100taka_draft.mp4; only an
audio track is added (voice only, no music yet). Nothing here is published.

    .venv/bin/python motion_graphics_poc/mix_100taka_tts.py

Inputs : outputs/tts100_line1.mp3 ... tts100_line5.mp3   (TTS, voice-01)
         outputs/short_100taka_draft.mp4                 (19 s, no audio)
Output : outputs/short_100taka_voice.mp4                 (gitignored)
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
TMP = Path("/tmp/tts100_build")
TMP.mkdir(exist_ok=True)

SOURCE = OUT / "short_100taka_draft.mp4"
TARGET = OUT / "short_100taka_voice.mp4"
DURATION = 19.0

# (slot start, slot length) of the five scenes: hook, spend, screen, boost, ask.
SLOTS = [(0.0, 4.0), (4.0, 3.0), (7.0, 4.0), (11.0, 5.0), (16.0, 3.0)]
LEAD = 0.15          # silence before the first word of each line
PAD = 0.03           # audio kept before/after each voiced span
VOICE_MONO_LUFS = -17.0   # equals -14 LUFS once the mono voice sits in both channels
MIX_LUFS = -14.0
CEILING = 0.89            # about -1 dBFS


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


def main():
    n = int(SR * DURATION)
    voice = np.zeros(n, dtype=np.float32)
    place = []
    for i, (start, length) in enumerate(SLOTS, 1):
        clip = trim(decode(OUT / f"tts100_line{i}.mp3"))
        a = int((start + LEAD) * SR)
        b = a + len(clip)
        if b > int((start + length) * SR):
            raise SystemExit(f"line {i} runs past its scene ({b / SR:.2f}s > {start + length:.2f}s)")
        voice[a:b] += clip
        place.append((a / SR, b / SR, start, start + length))
        print(f"line{i}: voice {a / SR:5.2f}-{b / SR:5.2f}s | scene {start:4.1f}-{start + length:4.1f}s")

    # Voice: level to target, tame peaks, remove rumble.
    write_wav32(TMP / "voice_raw.wav", voice)
    i_raw, tp_raw = loudness(TMP / "voice_raw.wav")
    gain = VOICE_MONO_LUFS - i_raw
    voice = ff_filter(voice, f"highpass=f=60,volume={gain:.2f}dB,"
                              f"alimiter=limit=0.84:level=0:attack=4:release=60", 1)
    print(f"\nvoice: I={i_raw} LUFS peak={tp_raw} dBFS -> gain {gain:+.2f} dB, limited at -1.5 dBFS")

    mix = np.repeat(voice[:, None], 2, axis=1)
    write_wav32(TMP / "mix_raw.wav", mix)
    i_mix, tp_mix = loudness(TMP / "mix_raw.wav")
    final_gain = MIX_LUFS - i_mix
    final = ff_filter(mix, f"volume={final_gain:.2f}dB,alimiter=limit={CEILING}:level=0:attack=4:release=60", 2)
    write_wav16(TMP / "mix.wav", final)
    i_fin, tp_fin = loudness(TMP / "mix.wav")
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


if __name__ == "__main__":
    main()
