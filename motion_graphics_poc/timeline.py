#!/usr/bin/env python3
"""Timing shared by render_100taka.py (picture) and mix_100taka_tts.py (sound), in seconds.

Every scene length is a multiple of 0.1 s, so each scene is a whole number of frames at 30 fps.
"""
FPS = 30

# (scene, length): hook | spend | screen | boost | ask
# The closing question is now spoken in full (tenth review), so the ask scene is 2.7 s longer than in
# the last cut (20.5 s -> 23.2 s). The other scenes keep their lengths.
SCENES = (("hook", 2.9), ("spend", 2.3), ("screen", 5.7), ("boost", 6.8), ("ask", 5.5))
DURATION = round(sum(length for _, length in SCENES), 3)       # 23.2 s

# Where each of the five voice lines starts. The pauses between lines are 0.21-0.25 s, except the
# two reading beats: 0.76 s after line 3 (the tenth review asked for the 1.1 s pause to be shorter;
# the three posts stay on screen) and 1.04 s after line 4 (the calculation stays on screen).
# Line 4 starts 0.57 s before the boost scene and ends 0.96 s before that scene ends; the closing
# question starts 0.08 s into the ask scene and ends 0.54 s before the final music hit.
VOICE_START = (0.03, 3.10, 5.45, 10.33, 17.78)

# The longest pause kept inside each line; a longer one is shortened to this.
# Lines 1-4: the hook came back from TTS with a 0.7 s gap in the middle, and line 4 with a 0.45 s
# one. Line 5: its natural 0.47 s pause between the question and "কমেন্টে বলো।" is kept.
MAX_PAUSE = (0.20, 0.20, 0.20, 0.20, 0.45)

# The music bed (make_music.py) lands its final hit here and rings out to DURATION.
MUSIC_HIT = 22.7
