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
- `assets/HindSiliguri-SemiBold.ttf`, `assets/HindSiliguri-Bold.ttf`, `assets/OFL-HindSiliguri.txt` — Hind Siliguri under SIL Open Font License 1.1.

## Composition

A high-contrast cold-open poses “১ পণ্য / ফ্রি AI → ৩টি হুক?”, then explicitly shows the AI prompt for a handmade notebook and three buyer angles. The next scene is labelled as AI draft hooks and displays the sample copy for gift, journaling and task-list audiences. The narration script and on-screen captions use the same sequence and wording. The final prompt “আপনার পণ্য কী? কমেন্টে বলুন।” invites a specific comment and the closing artwork echoes the first frame for a soft loop. The sample copy is illustrative, not a claim of sales results.

## The 100-taka Short (22.6 s, with voice)

`render_100taka.py` renders the "১০০ টাকা" Short: 1080x1920, 30 fps, H.264 at 8 Mbps, five scenes
(hook, spend, screen, boost, ask; 3.1, 2.3, 4.4, 7.2 and 5.6 s) with burned-in Bengali captions.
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
up to `MUSIC_HIT` (21.95 s) and rings out to `DURATION` (22.6 s). `crop_screen.py` cuts the prompt out of the user's AI-chat screenshot and applies the two
retouches described below. The MP4s in `outputs/` are not checked into Git.

### What the video shows, and where it comes from

Three colours on dark navy run through the whole video (eleventh review): lime for what matters,
cyan for the second voice, white for text; no other accent colour is used, and a border is drawn
only where it carries meaning. Each scene has one action, and the caption sits right under its
scene.

- The hook: "ডিজিটাল মার্কেটিংয়ে" enters with a slight glitch (its four bands are shifted a few
  pixels sideways for 0.3 s) and is plain after that (twelfth review). It starts at 80 % opacity
  and is at full opacity 0.08 s later (twenty-first pass, after the review of the twentieth: it
  used to start at 35 %, which made the first frame, the cover of the Short, dim). The 100-taka card then
  becomes the headline in one motion (fourteenth review: the tilt and the headline used to be two
  separate movements): it turns to face the viewer while its tilt straightens, its outline widens
  into a frame around the headline and its number grows into the headline's "১০০", so the card and
  the headline are never on screen as two copies of the same thing. Then the question "তুমি কী
  করবে?" and the three options one after the other (বুস্ট in lime, পোস্ট and অ্যাড in cyan;
  thirteenth review).
- The spend scene crosses out the boost button, the wallet opens, the card shrinks as it drops to
  the wallet's mouth, pauses there so that it is seen going in, slips inside, and the wallet
  closes: "সঞ্চয়" (fourteenth review: the card used to slide behind the wallet at full size). The
  caption sits close under the wallet.
- The screen scene is a chat. The chat panel is on screen from the first frame of the scene, with
  the voice (sixteenth pass: it used to appear only after the prompt had been sent, 1.4 s into
  the scene). The prompt is typed in the composer at the bottom of the panel, sent
  with a tap, and moves up to the top of the panel, where it stays. Each fact in the prompt is
  underlined when the post that uses it arrives. A row under the prompt lists what every post
  contains, "প্রতিটি পোস্টে: পণ্যের নাম · দাম · দোকানের নাম · ঠিকানা", and counts the posts made so
  far (১/৩ … ৩/৩). That row is the video's own note, not a line of the prompt: the twelfth review
  asked for the line "প্রতিটি পোস্টে পণ্যের নাম, দাম, দোকানের নাম ও ঠিকানা থাকতে হবে।" in the prompt,
  but the user's screenshot does not contain it, and nothing is added to the user's words. The
  three posts arrive one by one: post 1 in detail (the product photo on the left, the headline
  and the price on the right, the shop's address in a bar under them), then posts 2 and 3 as two
  brief previews under it: the post's number and its hook, the AI's own headline, in two lines at
  44 px, with a small label "পোস্ট ২-এর হুক" / "পোস্ট ৩-এর হুক" (eighteenth pass, after the review
  of the seventeenth: the headline at 38 px with the price and the address at 30 px under it was
  too small to read on a phone, and there was no room to make it larger in one line; the row
  above the posts still says that every post carries the product, the price, the shop and the
  address).
  The whole prompt is set at 56 px, in five lines (sixteenth pass: 41 and 44 px were still too
  small for the product, the price, the shop and the address). The chat panel is a quiet navy
  card and the prompt a plain dark card, neither outlined (seventeenth pass: the grey panel on
  the navy background and the prompt's hairline read as too much border).
  No mouse cursor is drawn anywhere; a tap is a small ring. The ripple of the tap on the send
  button stays at the bottom of the panel, where the tap was, and is small enough to stay inside
  the panel (nineteenth pass, after the review of the eighteenth: it used to travel up with the
  prompt and fall across the address line for a few frames).
- The text is one family in two weights, Hind Siliguri SemiBold and Bold (`type_bn.py`,
  `assets/HindSiliguri-*.ttf`, SIL OFL 1.1 in `assets/OFL-HindSiliguri.txt`). SemiBold is used for
  the large display text and for running text, Bold for numbers, chips and the headlines of the
  posts. The family was changed from Anek Bangla in the fifteenth pass: the fourteenth review found
  that Anek Bangla's Bengali 1 (১) read as a Latin "S", so "১০০" looked like "S00". Hind Siliguri
  Bold draws ১ with its flag and stem; in text that is not already Bold the Bengali digits are set
  in Bold, so every number in the video shows the same ১. The 13-second scripts keep Noto Sans
  Bengali.
  The glyphs are added together on one canvas, not pasted one over the other: pasting left thin
  cuts where the Bengali headline stroke crosses from one letter to the next (eleventh review).
  The canvas is also tall enough for the vowel signs above that stroke: they used to be cut off at
  its top edge, which made the letters look sliced (twelfth review).
- The prompt is the user's own AI-chat screenshot (`assets/screen/chat_prompt.png`), re-typeset for
  a phone. Two things are retouched, and nothing else: the red spell-check underline was painted
  out (the user's request, 2026-12-07), and the six square brackets around the product, the price
  and the shop were left out (the reviewer's request, 2026-12-08: on a phone they read as unfilled
  template placeholders). The words are as they were typed, with one exception: the shop's name
  is written "Rohan Bag House", the spelling the posts use; the screenshot has "Rohan bag house"
  and the fourteenth review asked for one spelling. The two instruction lines that follow in the
  screenshot are not shown.
- The three posts are the AI's own answers from the user's screenshots, re-typeset for a phone. Each
  one names the product, the price and the shop with its address. Post 2 carries one extra
  sentence, "অর্ডার করতে ইনবক্স করুন।", which the reviewer asked for and the user approved on
  2026-12-07; it is not part of the AI's answer.
- The product photo is `assets/screen/product_example.jpg`, an AI-generated picture of a handbag.
  It is not a photo of the shop's product, so post 1 carries the note "উদাহরণ ছবি · আসল পণ্য নয়"
  in a small strip on the photo itself, under the bag (fourteenth review: the strip used to be a
  wide bar that covered the address). To use a real photo, save it as
  `assets/screen/product_real.jpg` and render again: the renderer then shows that file, centred
  and cropped to the frame, without the note.
- The boost scene is read in three steps, one after the other, and only the current step is on
  screen; a chip names it: "১ · পোস্ট প্রকাশ ও ফলাফল" (the posts go out one by one and their inbox
  and confirmed-order bars rise from the baseline, each number a fixed gap above its bar),
  "২ · সবচেয়ে বেশি অর্ডার" (post 1 gets a quiet lime frame and a check mark; the three posts
  otherwise look alike, thirteenth review; the fourteenth review asked for a weaker highlight, so
  the frame is 2 px and the check mark is a ring with a tick, not a bright disc; the fifteenth
  review found the frame still a little too strong, so it is drawn at 42 % opacity; the review
  of the seventeenth pass asked for the pick to be shown more slowly, so the frame now fades in
  over 0.5 s, the check mark pops 0.25 s later over 0.5 s, and the chart stays for another
  0.6 s, 2.75 s in all) and
  "৩ · ১০০ টাকা বুস্টের হিসাব" (the chart leaves and the sample calculation takes its place, with
  the 100-taka note on the chip). The calculation shows four labelled numbers, one after the
  other: "অর্ডারের মূল্য ৳৫০০", "পণ্যের খরচ −৳২৫০", "বিজ্ঞাপন −৳১০০" and "প্রাথমিক অবশিষ্ট ৳১৫০";
  the 100 taka is marked with the note when the voice says it. The card starts with its title
  and grows by one row every time a number arrives (thirteenth review); its lower edge has
  finished moving before the new row starts to appear, so no row is ever drawn outside the card
  (fifteenth pass: the strip of what is left showed below the edge for a few frames). The legend
  ("ইনবক্স", "নিশ্চিত অর্ডার") and the tag "উদাহরণ · নমুনা সংখ্যা" are set at 40 and 38 px
  (sixteenth pass: 30 and 34 px were too small on a phone). The calculation card is 5 % larger
  and the whole group sits 16 px lower, so that it is centred in the safe area (seventeenth
  pass: it used to sit high in the frame); the bottom of the safe area stays empty.
- The inbox, order and ledger figures are sample numbers and are labelled "উদাহরণ · নমুনা সংখ্যা".
  They have no observation period behind them, so the chart does not say that the three posts
  were watched for the same length of time (the sixteenth review asked for that line only if it
  is true of real data).
  The orders are the ones that came before any boost, so the ledger is not a result of the boost:
  it is titled "নমুনা হিসাব: সম্ভাব্য মূল্য ও খরচ", shows under each label where the number comes
  from ("৫টি অর্ডার × ১০০ টাকা", "৫টি ব্যাগ × ৫০ টাকা", "১০০ টাকা বুস্টের সম্ভাব্য খরচ") and
  calls the result "প্রাথমিক অবশিষ্ট", not profit (twenty-first pass, after the review of the
  twentieth: the ১৫০ is the remainder of the sample calculation, not profit from the boost, and
  the voice already says "প্রাথমিক হিসাব"). Its first number is the potential value of the
  confirmed orders, not money already taken (an order can still be cancelled), and the note
  under it says so: "অর্ডার বাতিল, প্যাকেজিং ও ডেলিভারির খরচ এখনো বাদ দেওয়া হয়নি।" (the
  thirteenth review's wording; the title above already says "নমুনা হিসাব"). That note is set at
  56 px in two lines, larger than the rows above it (sixteenth pass: 46 px was still too small),
  and the voice line rides on the card's lower edge while the card grows, 28-35 px under it, so
  the space between the card and the caption is never empty (sixteenth pass: the caption used to
  stay at the bottom of the frame, up to 800 px under the card while it was growing and 98 px
  under it at the end).
  The review of the nineteenth pass found that the order of events was not plain on screen (the
  five orders could be read as the result of the boost), so the twentieth pass says it in two
  places: a line above the chart's legend, "বুস্ট দেওয়ার আগের পরীক্ষামূলক ফলাফল" (40 px), and the
  100 taka in the ledger is now called the potential cost of the boost. The chart still does not
  say that the three posts were watched for the same length of time: that is not known of the
  sample numbers.
- The closing question is spoken in full and shown in full, "ডিজিটাল মার্কেটিংয়ের জন্য ১০০ টাকা
  পেলে তুমি কী করতে? কমেন্টে বলো।" It appears in three steps with the voice (fourteenth review):
  "ডিজিটাল মার্কেটিংয়ের জন্য", then "১০০ টাকা পেলে তুমি কী করতে?" (sixteenth pass: it comes 0.47 s
  before the voice reaches it, with a small pop, so that the whole question is on screen sooner
  and long before the button), then the comment button, which
  is tapped on "কমেন্টে বলো" and whose three dots take turns while it breathes, so the card never
  stands still (twelfth review). The question pulses once when the voice reaches "কী করতে?"
  (fifteenth pass: the step from the question to the button was the longest time the picture
  did not move). The picture then holds for 1.1 s after the voice has finished
  (fourteenth review: 1.7 s was too long), with the music's last chord ringing out.
  `outputs/tts100_line5.mp3` is the `voice-01` take; its 0.47 s pause before "কমেন্টে বলো।" is kept.
- Line 4 is "যে পোস্টে বেশি অর্ডার আসে এবং প্রাথমিক হিসাবেও লাভের সুযোগ থাকে, ১০০ টাকা শুধু সেই পোস্টেই
  বুস্ট করতাম।" (the ninth review's wording: "খরচ বাদেও লাভ থাকে" claimed more than the sample
  calculation shows), and the caption in the boost scene says the same words (the twelfth review
  wrote "Boost" in Latin letters).
  `outputs/tts100_line4.mp3` is the `voice-01` take as it came, with its own pauses (after "আসে"
  and at the comma) shortened to 0.2 s.
- The voice files have been measured (lengths, pauses, levels, position in the mix), not listened
  to. If a take sounds wrong, regenerate it and replace the file in `outputs/`.
- The video is 22.6 s. The pauses between the lines are 0.21, 0.25, 0.53 and 0.57 s; the last line
  is spoken at 17.08-21.46 s, 0.48 s before the final music hit, and the picture holds for 1.14 s
  after the voice has finished.
