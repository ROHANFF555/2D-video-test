#!/usr/bin/env python3
"""Timing shared by render_100taka.py (picture) and mix_100taka_tts.py (sound), in seconds.

Every scene length is a multiple of 0.1 s, so each scene is a whole number of frames at 30 fps.
"""
FPS = 30

# (scene, length): hook | spend | screen | boost | ask
# The screen scene and the boost scene are each 1.0 s longer than in the last cut (18.5 s -> 20.5 s):
# the three posts and the sample calculation each get a second more to be read (ninth review).
SCENES = (("hook", 2.9), ("spend", 2.3), ("screen", 5.7), ("boost", 6.8), ("ask", 2.8))
DURATION = round(sum(length for _, length in SCENES), 3)       # 20.5 s

# Where each of the five voice lines starts. The pauses between lines are 0.21-0.25 s, except the
# two reading beats: 1.08 s after line 3 (the three posts stay on screen) and 0.72 s after line 4
# (the calculation stays on screen). Line 4 starts 0.25 s before the boost scene and ends 0.64 s
# before that scene ends; the closing call to comment starts 0.08 s into the ask scene and ends
# 0.54 s before the final music hit.
VOICE_START = (0.03, 3.10, 5.45, 10.65, 17.78)

# A pause inside a line that is longer than this is shortened to this
# (the hook came back from TTS with a 0.7 s gap in the middle).
MAX_PAUSE = 0.20

# The music bed (make_music.py) lands its final hit here and rings out to DURATION.
MUSIC_HIT = 20.0
