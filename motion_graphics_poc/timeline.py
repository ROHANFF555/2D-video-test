#!/usr/bin/env python3
"""Timing shared by render_100taka.py (picture) and mix_100taka_tts.py (sound), in seconds.

Every scene length is a multiple of 0.1 s, so each scene is a whole number of frames at 30 fps.
"""
FPS = 30

# (scene, length): hook | spend | screen | boost | ask
# The hook is 0.2 s shorter than in the last cut and the boost scene 0.5 s shorter; the screen
# scene and the closing question got that time, because both carry text that has to be read.
SCENES = (("hook", 2.9), ("spend", 2.4), ("screen", 4.7), ("boost", 5.5), ("ask", 3.0))
DURATION = round(sum(length for _, length in SCENES), 3)       # 18.5 s

# Where each of the five voice lines starts. The pauses between lines are 0.26-0.34 s.
# Line 4 ends 0.11 s after the boost scene does; the closing question then starts 0.34 s later.
VOICE_START = (0.03, 3.15, 5.55, 9.97, 15.95)

# A pause inside a line that is longer than this is shortened to this
# (the hook came back from TTS with a 0.7 s gap in the middle).
MAX_PAUSE = 0.20

# The music bed (make_music.py) lands its final hit here and rings out to DURATION.
MUSIC_HIT = 18.0
