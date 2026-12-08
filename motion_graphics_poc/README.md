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
- `render_100taka.py`, `timeline.py`, `mix_100taka_tts.py`, `make_music.py`, `type_bn.py` — the 100-taka Short.
- `voice_script_bn.md` — Bengali voiceover lines and intended time windows.
- `assets/NotoSansBengali.ttf`, `assets/OFL.txt` — Noto Sans Bengali under SIL Open Font License 1.1.
- `assets/AnekBangla-SemiBold.ttf`, `assets/AnekBangla-Bold.ttf`, `assets/OFL-AnekBangla.txt` — Anek Bangla under SIL Open Font License 1.1.

## Composition

A high-contrast cold-open poses “১ পণ্য / ফ্রি AI → ৩টি হুক?”, then explicitly shows the AI prompt for a handmade notebook and three buyer angles. The next scene is labelled as AI draft hooks and displays the sample copy for gift, journaling and task-list audiences. The narration script and on-screen captions use the same sequence and wording. The final prompt “আপনার পণ্য কী? কমেন্টে বলুন।” invites a specific comment and the closing artwork echoes the first frame for a soft loop. The sample copy is illustrative, not a claim of sales results.

## The 100-taka Short (23.2 s, with voice)

`render_100taka.py` renders the "১০০ টাকা" Short: 1080x1920, 30 fps, H.264 at 8 Mbps, five scenes
(hook, spend, screen, boost, ask; 2.9, 2.3, 5.7, 6.8 and 5.5 s) with burned-in Bengali captions.
`mix_100taka_tts.py` adds the five
`voice-01` lines and a music bed, ducks the music under the voice and normalises the mix to -14 LUFS.

From the repository root:

```bash
.venv/bin/python motion_graphics_poc/render_100taka.py --output outputs/short_100taka_draft.mp4
.venv/bin/python motion_graphics_poc/mix_100taka_tts.py --music assets/music/track1_upbeat.wav \
    --output outputs/short_100taka_music1.mp4
```

Scene lengths, the start of every voice line and the longest pause kept inside each line live in
`timeline.py`, which both scripts read.
`make_music.py` synthesizes the three beds in `assets/music/`; each is written for whole bars
up to `MUSIC_HIT` (22.7 s) and rings out to `DURATION` (23.2 s). `crop_screen.py` cuts the prompt out of the user's AI-chat screenshot and applies the two
retouches described below. The MP4s in `outputs/` are not checked into Git.

### What the video shows, and where it comes from

Each part has its own layout (tenth review): the hook is big type and the 100-taka note on a dotted
background, the spend scene crosses out the boost button and puts the note in a pocket, the screen
scene is a chat, the boost scene is a bar chart read in three steps, and the closing scene is the
question with one call to action. No mouse cursor is drawn anywhere; a tap is a small ring.

- The text is one family in two weights, Anek Bangla SemiBold and Bold (`type_bn.py`,
  `assets/AnekBangla-*.ttf`, SIL OFL 1.1 in `assets/OFL-AnekBangla.txt`). Its Bengali 1 (১) is
  angular, so "১০০" no longer reads as "S00". The 13-second scripts keep Noto Sans Bengali.
- The prompt is the user's own AI-chat screenshot (`assets/screen/chat_prompt.png`), re-typeset for
  a phone. Two things are retouched, and nothing else: the red spell-check underline was painted
  out (the user's request, 2026-12-07), and the six square brackets around the product, the price
  and the shop were left out (the reviewer's request, 2026-12-08: on a phone they read as unfilled
  template placeholders). The words are as they were typed. The first line,
  "আমার দোকানের জন্য তিনটি ফেসবুক পোস্ট লিখে দাও।", stays on screen for the whole scene; the rest
  is sent with a tap on the send button.
- The three posts are the AI's own answers from the user's screenshots, re-typeset for a phone. Each
  one names the product, the price and the shop with its address. Post 2 carries one extra
  sentence, "অর্ডার করতে ইনবক্স করুন।", which the reviewer asked for and the user approved on
  2026-12-07; it is not part of the AI's answer.
- Post 1 is shown large, with the product photo above its text, so the photo and the AI's words are
  read together. The other two are small previews under the line "আরও ২টি পোস্ট তৈরি হয়েছে।". All
  three stay on screen together for the last 3.6 s of the scene; in the reading beat after the
  voice line each post is outlined in turn.
- The product photo is `assets/screen/product_example.jpg`, an AI-generated picture of a handbag.
  It is not a photo of the shop's product, so the picture carries the note "উদাহরণ ছবি · আসল পণ্য
  নয়". To use a real photo, save it as `assets/screen/product_real.jpg` and render again: the
  renderer then shows that file, centred and cropped to the frame, without the note.
- The boost scene is read in three steps, one after the other, and a chip names the current step:
  "১ · তিনটি পোস্টের ফলাফল" (the inbox and confirmed-order bars of the three posts), "২ · সবচেয়ে
  বেশি অর্ডার" (post 1 is picked, the other two step back) and "৩ · ১০০ টাকা বুস্টের হিসাব" (the
  sample calculation, with the 100-taka note on the chip). The 100 taka is the third term of the
  calculation, "বিজ্ঞাপন বাজেট", and is underlined when the voice says it.
- The inbox, order and ledger figures are sample numbers and are labelled "উদাহরণ · নমুনা সংখ্যা".
  The orders are the ones that came before any boost, so the ledger is not a result of the boost:
  it is titled "নমুনা হিসাব: সম্ভাব্য মূল্য ও খরচ", shows where each number comes from
  ("৫টি অর্ডার × ১০০", "৫টি ব্যাগ × ৫০", "বিজ্ঞাপন বাজেট") and calls the result "অবশিষ্ট", not
  profit. Its first number is the potential value of the confirmed orders, not money already taken
  (an order can still be cancelled), and the warning under it says so: "অর্ডার বাতিল হতে পারে ·
  প্যাকেজিং ও ডেলিভারি খরচ বাদ" (an amber pill with a warning sign).
- The closing question is spoken in full and shown in full, "ডিজিটাল মার্কেটিংয়ের জন্য ১০০ টাকা
  পেলে তুমি কী করতে? কমেন্টে বলো।" (the tenth review asked for the whole question in the voice).
  `outputs/tts100_line5.mp3` is the new `voice-01` take; its 0.47 s pause before "কমেন্টে বলো।" is
  kept.
- Line 4 is "যে পোস্টে বেশি অর্ডার আসে এবং প্রাথমিক হিসাবেও লাভের সুযোগ থাকে, ১০০ টাকা শুধু সেটিতেই
  বুস্ট করতাম।" (the ninth review's wording: "খরচ বাদেও লাভ থাকে" claimed more than the sample
  calculation shows), and the caption in the boost scene says the same words.
  `outputs/tts100_line4.mp3` is the `voice-01` take as it came, with its own pauses (after "আসে"
  and at the comma) shortened to 0.2 s.
- The voice files have been measured (lengths, pauses, levels, position in the mix), not listened
  to. If a take sounds wrong, regenerate it and replace the file in `outputs/`.
- The video is 23.2 s. The pause after the AI part is 0.76 s (it was 1.08 s); the last line is
  spoken at 17.78-22.16 s, 0.53 s before the final music hit.
