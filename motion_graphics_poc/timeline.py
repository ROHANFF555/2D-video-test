#!/usr/bin/env python3
"""Timing shared by render_100taka.py (picture) and mix_100taka_tts.py (sound), in seconds.

Every scene length is a multiple of 0.1 s, so each scene is a whole number of frames at 30 fps.
"""
FPS = 30

# (scene, length): hook | spend | screen | boost | ask
# The spend scene is 0.1 s shorter and the boost scene 0.3 s longer than in the last cut: the
# ledger now also says where its numbers come from and which costs it does not count.
SCENES = (("hook", 2.9), ("spend", 2.3), ("screen", 4.7), ("boost", 5.8), ("ask", 2.8))
DURATION = round(sum(length for _, length in SCENES), 3)       # 18.5 s

# Where each of the five voice lines starts. The pauses between lines are 0.20-0.30 s.
# Line 4 ends just before the boost scene does; the closing call to comment then starts 0.27 s
# later and ends 0.28 s before the final music hit.
VOICE_START = (0.03, 3.10, 5.45, 9.80, 16.04)

# A pause inside a line that is longer than this is shortened to this
# (the hook came back from TTS with a 0.7 s gap in the middle).
MAX_PAUSE = 0.20

# The music bed (make_music.py) lands its final hit here and rings out to DURATION.
MUSIC_HIT = 18.0
