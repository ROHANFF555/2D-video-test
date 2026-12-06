#!/usr/bin/env python3
"""Timing shared by render_100taka.py (picture) and mix_100taka_tts.py (sound), in seconds.

Every scene length is a multiple of 0.1 s, so each scene is a whole number of frames at 30 fps.
"""
FPS = 30

# (scene, length): hook | spend | screen | boost | ask
SCENES = (("hook", 3.1), ("spend", 2.4), ("screen", 4.4), ("boost", 6.0), ("ask", 2.6))
DURATION = round(sum(length for _, length in SCENES), 3)       # 18.5 s

# Where each of the five voice lines starts. The pauses between lines are 0.23-0.35 s.
VOICE_START = (0.10, 3.25, 5.70, 10.05, 16.05)

# A pause inside a line that is longer than this is shortened to this
# (the new hook came back with a 0.7 s gap in the middle).
MAX_PAUSE = 0.25

# The music bed (make_music.py) lands its final hit here and rings out to DURATION.
MUSIC_HIT = 18.0
