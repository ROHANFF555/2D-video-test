#!/usr/bin/env python3
"""Timeline of the twenty-sixth pass (2026-12-11).

Every scene length is a multiple of 0.1 s, so each scene is a whole number of frames at 30 fps.

Twenty-fourth to twenty-sixth passes: the first voice line says the whole question, "ডিজিটাল মার্কেটিংয়ে ১০০ টাকা?
কী করবে?" (3.00 s), so the hook is 4.6 s. The calculation is a half-height card shown in two
parts, and the hold after its last line is gone, so the boost scene is 8.9 s. The video is 21.4 s.
The six voice lines are voice-02; their lengths after trimming are 3.00, 1.39, 3.12, 3.64, 4.78
and 3.79 s.
"""
FPS = 30

# (scene, length): hook | screen | boost (chart, then the calculation) | ask
SCENES = (("hook", 4.6), ("screen", 3.3), ("boost", 8.9), ("ask", 4.6))
DURATION = round(sum(length for _, length in SCENES), 3)       # 21.4 s

# Where each of the six voice lines starts (the files are listed in mix_100taka_tts.VOICE_FILES).
#   1  ডিজিটাল মার্কেটিংয়ে ১০০ টাকা? কী করবে?                    0.03-3.03   (hook)
#   2  এখনই খরচ করতাম না।                                   3.13-4.52   (hook)
#   3  আগে AI দিয়ে ফ্রি পোস্ট করে পরীক্ষা করতাম।              4.75-7.87   (screen)
#   4  শুধু বেশি অর্ডার আসা পোস্টেই ১০০ টাকা দিয়ে বুস্ট করতাম।  8.05-11.69  (boost: chart)
#   5  ধরা যাক, বুস্টে আরও তিনটি অর্ডার এলে ১৪০ টাকা বেশি থাকে। 11.84-16.62 (boost: calculation)
#   6  তুমি কোনটা করতে? এক, দুই বা তিন কমেন্টে বলো।           16.90-20.69 (ask)
VOICE_START = (0.03, 3.13, 4.75, 8.05, 11.84, 16.90)

# The longest pause kept inside each line; a longer one is shortened to this.
# Line 6 came from TTS with a 0.45 s pause after the question and 0.3-0.45 s between the items of
# the list; they are shortened to 0.25 s, which still leaves a beat after the question.
MAX_PAUSE = (0.20, 0.20, 0.20, 0.20, 0.20, 0.25)

# The music bed (make_music.py) lands its final hit here and rings out to DURATION (21.4 s).
# The picture returns to its first frame over this ring-out, so the Short loops without a jump.
MUSIC_HIT = 20.85
