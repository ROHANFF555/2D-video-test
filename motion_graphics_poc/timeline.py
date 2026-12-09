#!/usr/bin/env python3
"""Timing shared by render_100taka.py (picture) and mix_100taka_tts.py (sound), in seconds.

Every scene length is a multiple of 0.1 s, so each scene is a whole number of frames at 30 fps.
"""
FPS = 30

# (scene, length): hook | spend | screen | boost | ask
# Twelfth pass (eleventh review): the hook is 0.2 s longer so the question and its three options
# stay on screen; the screen scene is shorter (the three posts arrive while the line is spoken)
# and the boost scene takes that time, so the chart is on screen for two seconds before the
# calculation replaces it. The pauses between the voice lines are 0.5-0.6 s.
# Fourteenth pass (thirteenth review): the ask scene is 0.8 s longer, so the closing question
# holds for 1.7 s after the voice has finished (it was 0.9 s).
# Fifteenth pass (fourteenth review): the hold is shortened again, to 1.1 s; the question now
# appears in three steps with the voice, so it no longer needs the long hold to be read.
SCENES = (("hook", 3.1), ("spend", 2.3), ("screen", 4.4), ("boost", 7.2), ("ask", 5.6))
DURATION = round(sum(length for _, length in SCENES), 3)       # 22.6 s

# Where each of the five voice lines starts.
# Line 1 ends at 2.89 s; line 2 starts with the spend scene. Line 3 (5.45-9.57 s) ends 0.23 s before
# the screen scene does; line 4 starts 0.30 s into the boost scene (0.53 s after line 3) and ends
# 0.49 s before that scene ends; line 5 starts 0.08 s into the ask scene (0.57 s after line 4) and
# ends 0.49 s before the final music hit, 1.14 s before the end of the video.
VOICE_START = (0.03, 3.10, 5.45, 10.10, 17.08)

# The longest pause kept inside each line; a longer one is shortened to this.
# Lines 1-4: the hook came back from TTS with a 0.7 s gap in the middle, and line 4 with a 0.45 s
# one. Line 5: its natural 0.47 s pause between the question and "কমেন্টে বলো।" is kept.
MAX_PAUSE = (0.20, 0.20, 0.20, 0.20, 0.45)

# The music bed (make_music.py) lands its final hit here and rings out to DURATION (22.6 s).
MUSIC_HIT = 21.95
