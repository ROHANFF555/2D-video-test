#!/usr/bin/env python3
"""Timing shared by render_100taka.py (picture) and mix_100taka_tts.py (sound), in seconds.

Every scene length is a multiple of 0.1 s, so each scene is a whole number of frames at 30 fps.

Twenty-second pass (the second "claude ai" review, 2026-12-10): the video is re-cut. The answer
comes right after the twist, the end card is 1.0 s shorter and the last line ends 0.16 s before
the final music hit. The seven voice lines are new (voice-02); their lengths after trimming are
1.67, 1.99, 1.99, 3.12, 2.96, 4.09 and 3.79 s.
"""
FPS = 30

# (scene, length): hook | screen | boost (chart, then the calculation) | ask
SCENES = (("hook", 6.0), ("screen", 3.3), ("boost", 7.5), ("ask", 4.6))
DURATION = round(sum(length for _, length in SCENES), 3)       # 21.4 s

# Where each of the seven voice lines starts.
#   1  ১০০ টাকা? কী করবে?                                  0.03-1.70   (hook)
#   2  আমি হলে এখনই খরচ করতাম না।                           1.85-3.84   (hook)
#   3  শুধু জেতা পোস্টে বুস্ট করতাম।                         4.00-5.99   (hook)
#   4  আগে AI দিয়ে ফ্রি পোস্ট করে পরীক্ষা করতাম।              6.15-9.27   (screen)
#   5  তারপর বেশি অর্ডার আসা পোস্টেই ১০০ টাকা দিতাম।          9.45-12.41  (boost: chart)
#   6  বুস্টে আরও তিনটি অর্ডার এলে ১৪০ টাকা বেশি থাকে।        12.60-16.69 (boost: calculation)
#   7  তুমি কোনটা করতে? এক, দুই বা তিন কমেন্টে বলো।           16.90-20.69 (ask)
VOICE_START = (0.03, 1.85, 4.00, 6.15, 9.45, 12.60, 16.90)

# The longest pause kept inside each line; a longer one is shortened to this.
# Line 7 came from TTS with a 0.45 s pause after the question and 0.3-0.45 s between the items of
# the list; they are shortened to 0.25 s, which still leaves a beat after the question.
MAX_PAUSE = (0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.25)

# The music bed (make_music.py) lands its final hit here and rings out to DURATION (21.4 s).
MUSIC_HIT = 20.85
