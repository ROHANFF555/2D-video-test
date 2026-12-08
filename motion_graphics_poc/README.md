# Bengali Shorts motion-graphics POC

A standalone renderer for the 13-second, 9:16 Bengali no-voice draft. All illustrations, animated shapes and the music bed are generated in code; no web images, stock clips, or TTS are used. The draft MP4 is intentionally not checked into Git.

## Render

From the repository root (Python 3.10+):

```bash
python3 -m venv .venv
.venv/bin/pip install -r motion_graphics_poc/requirements.txt
.venv/bin/python motion_graphics_poc/render_short.py --output outputs/short_no_voice.mp4
```

The renderer streams RGB frames directly to the FFmpeg executable bundled by `imageio-ffmpeg` (no full-video frame buffer). It targets 720x1280 at 30 fps, H.264 `veryfast`, AAC, 13 seconds. It shapes Bengali text with HarfBuzz and renders glyph bitmaps with FreeType to preserve conjuncts even where Pillow lacks libraqm.

When a user-provided recording arrives, pass it to the optional `--voice` flag; the script mixes it with the original generated bed and ducks the music under speech:

```bash
.venv/bin/python motion_graphics_poc/render_short.py --voice path/to/recording.wav --output outputs/short_with_voice.mp4
```

The current no-voice MP4 has timed Bengali captions representing the supplied recording script. The final 0.45 seconds return to the cold-open artwork for a soft visual loop. If the user's actual voice timing differs, re-time those captions and scene cues against that recording before producing the final.

## Project files

- `render_short.py` — animation, Bengali glyph rendering, original synthesized music and streaming MP4 export.
- `voice_script_bn.md` — Bengali voiceover lines and intended time windows.
- `assets/NotoSansBengali.ttf`, `assets/OFL.txt` — Noto Sans Bengali under SIL Open Font License 1.1.

## Composition

A high-contrast cold-open poses “১ পণ্য / ফ্রি AI → ৩টি হুক?”, then explicitly shows the AI prompt for a handmade notebook and three buyer angles. The next scene is labelled as AI draft hooks and displays the sample copy for gift, journaling and task-list audiences. The narration script and on-screen captions use the same sequence and wording. The final prompt “আপনার পণ্য কী? কমেন্টে বলুন।” invites a specific comment and the closing artwork echoes the first frame for a soft loop. The sample copy is illustrative, not a claim of sales results.

## The 100-taka Short (18.5 s, with voice)

`render_100taka.py` renders the "১০০ টাকা" Short: 1080x1920, 30 fps, H.264 at 8 Mbps, five scenes
(hook, spend, screen, boost, ask; 2.9, 2.3, 4.7, 5.8 and 2.8 s) with burned-in Bengali captions.
`mix_100taka_tts.py` adds the five
`voice-01` lines and a music bed, ducks the music under the voice and normalises the mix to -14 LUFS.

From the repository root:

```bash
.venv/bin/python motion_graphics_poc/render_100taka.py --output outputs/short_100taka_draft.mp4
.venv/bin/python motion_graphics_poc/mix_100taka_tts.py --music assets/music/track1_upbeat.wav \
    --output outputs/short_100taka_music1.mp4
```

Scene lengths and the start of every voice line live in `timeline.py`, which both scripts read.
`make_music.py` synthesizes the three beds in `assets/music/` and expects `MUSIC_HIT` to stay at
18.0 s. `crop_screen.py` cuts the prompt out of the user's AI-chat screenshot and applies the two
retouches described below. The MP4s in `outputs/` are not checked into Git.

What the video shows, and where it comes from:

- The prompt is the user's own AI-chat screenshot (`assets/screen/chat_prompt.png`). Two things
  are retouched in the crop, and nothing else: the red spell-check underline was painted out (the
  user's request, 2026-12-07), and the six square brackets around the product, the price and the
  shop were cut out and the line closed up (the reviewer's request, 2026-12-08: on a phone they
  read as unfilled template placeholders). The words between them are as they were typed.
- The three posts are the AI's own answers from the user's screenshots, re-typeset for a phone. Each
  one names the product, the price and the shop with its address. Post 2 carries one extra
  sentence, "অর্ডার করতে ইনবক্স করুন।", which the reviewer asked for and the user approved on
  2026-12-07; it is not part of the AI's answer.
- In the screen scene the product, price, shop and address of the prompt stay on screen under the
  key line for the whole scene, one field per line (cut from the same screenshot). Post 1 is shown
  large; a line between it and the two small previews says "আরও ২টি পোস্ট তৈরি হয়েছে।", so that
  the other two need not be read. All three stay on screen together for 2.6 s before the scene
  ends.
- The inbox, order and ledger figures in the boost scene are sample numbers and are labelled
  "উদাহরণ · নমুনা সংখ্যা, আসল হিসাব নয়", with a second line, "তিনটি পোস্টের সমান সময়ের ফলাফল"
  (the real cost per bag is not known). The budget is a
  total: "মোট ১০০ টাকা বিজ্ঞাপনের বাজেট". The orders are the ones that came before any boost
  ("বুস্টের আগে বেশি অর্ডার", "নিশ্চিত অর্ডার ৫"), so the ledger is not a result of the boost: it
  is titled "নমুনা হিসাব: অর্ডারের সম্ভাব্য মূল্য ও সম্ভাব্য বিজ্ঞাপন বাজেট", shows where each
  number comes from ("৫টি অর্ডার × ১০০", "৫টি ব্যাগ × ৫০", "সম্ভাব্য বাজেট") and calls the result
  "অবশিষ্ট", not profit. Its first number is the potential value of the confirmed orders, not
  money already taken (an order can still be cancelled), and the line under the card says so:
  "অর্ডার বাতিল হতে পারে; প্যাকেজিং, ডেলিভারি ও অন্যান্য খরচ বাদ দেওয়ার আগে".
- The closing question on screen is "ডিজিটাল মার্কেটিংয়ের জন্য ১০০ টাকা পেলে তুমি কী করতে?"; the
  voice says its end and the call to comment, "তুমি কী করতে? কমেন্টে বলো।".
- Line 4 is "যে পোস্টে বেশি অর্ডার আসে এবং খরচ বাদেও লাভ থাকে, ১০০ টাকা শুধু সেটিতেই বুস্ট
  করতাম।" (`outputs/tts100_line4_q.mp3`, the raw take), and the caption in the boost scene says
  the same words. In `outputs/tts100_line4.mp3` the take's own pauses are kept (after "আসে",
  before "থাকে" and at the comma) and the clause after the comma is slowed with ffmpeg `atempo`
  (0.92); the pitch is unchanged.
