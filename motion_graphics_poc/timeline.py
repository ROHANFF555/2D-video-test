#!/usr/bin/env python3
"""Timing shared by render_100taka.py (picture) and mix_100taka_tts.py (sound), in seconds.

Every scene length is a multiple of 0.1 s, so each scene is a whole number of frames at 30 fps.

Twenty-third pass (the third "claude ai" review, 2026-12-11): the hook is cut from 6.0 s to 3.2 s
(the answer line leaves the hook and comes back with the chart), the calculation is held about
1.8 s longer, and the video is 21.0 s. The six voice lines are voice-02; their lengths after
trimming are 1.67, 1.39, 3.12, 3.64, 4.78 and 3.79 s.
"""
FPS = 30

# (scene, length): hook | screen | boost (chart, then the calculation) | ask
SCENES = (("hook", 3.2), ("screen", 3.3), ("boost", 9.9), ("ask", 4.6))
DURATION = round(sum(length for _, length in SCENES), 3)       # 21.0 s

# Where each of the six voice lines starts (the files are listed in mix_100taka_tts.VOICE_FILES).
#   1  ১০০ টাকা? কী করবে?                                  0.03-1.70   (hook)
#   2  এখনই খরচ করতাম না।                                   1.80-3.19   (hook)
#   3  আগে AI দিয়ে ফ্রি পোস্ট করে পরীক্ষা করতাম।              3.35-6.47   (screen)
#   4  শুধু বেশি অর্ডার আসা পোস্টেই ১০০ টাকা দিয়ে বুস্ট করতাম।  6.65-10.29  (boost: chart)
#   5  ধরা যাক, বুস্টে আরও তিনটি অর্ডার এলে ১৪০ টাকা বেশি থাকে। 10.44-15.22 (boost: calculation)
#   6  তুমি কোনটা করতে? এক, দুই বা তিন কমেন্টে বলো।           16.50-20.29 (ask)
VOICE_START = (0.03, 1.80, 3.35, 6.65, 10.44, 16.50)

# The longest pause kept inside each line; a longer one is shortened to this.
# Line 6 came from TTS with a 0.45 s pause after the question and 0.3-0.45 s between the items of
# the list; they are shortened to 0.25 s, which still leaves a beat after the question.
MAX_PAUSE = (0.20, 0.20, 0.20, 0.20, 0.20, 0.25)

# The music bed (make_music.py) lands its final hit here and rings out to DURATION (21.0 s).
# The picture returns to its first frame over this ring-out, so the Short loops without a jump.
MUSIC_HIT = 20.45
