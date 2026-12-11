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

## The 100-taka Short (21.4 s, with voice)

`render_100taka.py` renders the "১০০ টাকা" Short: 1080x1920, 30 fps, H.264 at 8 Mbps, four scenes
(hook, screen, boost, ask; 4.6, 3.3, 8.9 and 4.6 s) with burned-in Bengali captions.
`mix_100taka_tts.py` adds the six
`voice-02` lines and a music bed, ducks the music under the voice and normalises the mix to -14 LUFS.

From the repository root:

```bash
.venv/bin/python motion_graphics_poc/render_100taka.py --output outputs/short_100taka_draft.mp4
.venv/bin/python motion_graphics_poc/mix_100taka_tts.py --music assets/music/track1_upbeat.wav \
    --output outputs/short_100taka_music1.mp4
```

Scene lengths, the start of every voice line and the longest pause kept inside each line live in
`timeline.py`, which both scripts read.
`make_music.py` synthesizes the three beds in `assets/music/`; each is written for whole bars
up to `MUSIC_HIT` (20.85 s) and rings out to `DURATION` (21.4 s). `crop_screen.py` cuts the prompt out of the user's AI-chat screenshot and applies the two
retouches described below. The MP4s in `outputs/` are not checked into Git.

### What the video shows, and where it comes from

#### The twenty-fourth to twenty-sixth passes (2026-12-11): the cut as it is now

The user's review of the twenty-third pass (a Bengali message with a screenshot of the
calculation card) asked for four things. The video is 21.4 s long again and has the same six
`voice-02` lines; line 1 is a new take.

- **The first voice line says the whole question.** "ডিজিটাল মার্কেটিংয়ে ১০০ টাকা? কী করবে?"
  (`outputs/tts100_hook_q.mp3`, 3.00 s after trimming), so the hook is 4.6 s. The headline
  "১০০ টাকা?" is whole on the first frame and moves up while the voice says "ডিজিটাল মার্কেটিংয়ে";
  "কী করবে?" follows word by word (2.4-3.0 s) and the three options as chips. The twist
  "এখনই খরচ করতাম না" appears in its place at 3.07 s, word by word as it is spoken, and stays to
  the last frame of the hook. The 2-3 s hook asked for in the third review cannot hold with this
  line: the question ends at 3.03 s and the twist at 4.52 s.
- **The line under the three options is not wiped away.** The review said that the line under
  "১ বুস্ট / ২ পোস্ট / ৩ অ্যাড" was "নিচ দিয়ে মুছে গেছে". That line is the twist; it used to vanish
  when the hook cut to the screen scene. It now stays where it is until the hook ends, and it
  does not slide in from below either.
- **The calculation card is shown half at a time.** Part 1 (12.0-14.6 s): "বুস্টের আগে", 4 orders,
  ৳320 (৮০০ − ৪৮০), and the assumption "১০০ টাকা বুস্টে আরও ৩টি অর্ডার" with three bag icons. When the
  voice has done with it, part 1 is wiped (14.6-14.8 s) and part 2 comes in (14.8-16.8 s):
  "বুস্টের পরে", 7 orders, ৳460 (১৪০০ − ৮৪০ − ১০০), the banner "৳১৪০ বেশি" and the note
  "প্যাকেজিং ও ডেলিভারির খরচ বাদ". The card is half as tall as before (400 px instead of 810 px).
  The screenshot showed the card of an older cut; the chart was the other card that could have
  been meant, and the user has not said which.
- **No still parts.** The review: where there is voice something must be shown, "স্থির রাখা যাবে না".
  A frame-by-frame scan of the rendered MP4 (fewer than 60 px changing by more than 12 levels
  between consecutive frames, three thresholds) finds no stretch of 0.3 s or more without change;
  the longest stretch with almost no change is two frames (0.07 s). Every word of the voice now
  has something moving on screen while it is spoken: the headline swells on "১০০ টাকা", the twist
  lights up word by word, the three posts arrive on "পোস্ট করে" and are looked at in turn on
  "পরীক্ষা করতাম", the chart's numbers count up, its pill swells and its frame ripples on "বুস্ট"
  and once more on "করতাম", the three assumed orders pop in on "তিনটি" and hop on "অর্ডার", and a
  light sweeps over "৳১৪০ বেশি" before it swells on "বেশি". The card no longer waits after the
  voice has finished.
- **Text.** No text is smaller than 40 px (248 calls, 81 unique, none shrunk to fit), measured on
  sample frames rendered by the script.
- **Voice.** Line 1 is the new take `tts100_hook_q.mp3`; the other five lines are unchanged
  (`tts100_hook_twist.mp3`, `tts100_line4.mp3`, `tts100_boost_pick.mp3`, `tts100_boost_calc.mp3`,
  `tts100_line7.mp3`). `tts100_line1.mp3` is no longer used and stays in `outputs/`. The files
  have been measured, not listened to; the word times the motion is tied to were read from the
  sound's bursts and are not confirmed by ear.

#### The twenty-third pass (2026-12-11): the previous cut

The third "claude ai" review of the twenty-second pass (21.4 s) asked for five things, and the user
asked for all of them at once. The video became 21.0 s long and has six voice lines.

- **Hook (0-3.2 s), 3.2 s instead of 6 s.** "১০০ টাকা?" is whole on the first frame, "কী করবে?"
  follows word by word (0.86-1.04 s) and the three options as chips (1.10-1.30 s), so the question
  is complete in the first 1.7 s, as the voice finishes it. The twist is on screen at 1.72 s,
  "এখনই খরচ করতাম না", with "এখনই" in lime and underlined as it is spoken (1.80-3.19 s). The
  answer line of the previous cut ("শুধু জেতা পোস্টে বুস্ট করতাম") has left the hook; the answer
  comes back with the chart.
- **Screen (3.2-6.5 s).** The prompt is typed in 0.5 s and sent; post 1 arrives in detail with a
  larger photo (480x337 instead of 380x267), a 52 px headline and its price in two lines (48 and
  64 px); posts 2 and 3 as two compact tiles. The shop's address is not shown any more (the
  review: too much small text), and the note that the photo is an example is a 44 px pill on the
  photo itself.
- **Boost (6.5-16.4 s).** The chart carries three numbers, not six: the confirmed orders of the
  three posts, 4, 1 and 0, in 120 px type; the messages are not shown. Post 1 is picked at 1.6 s
  into the scene, the other two step back, and "সবচেয়ে বেশি" gives way to "১০০ টাকা বুস্ট" as the
  voice says so. An amber notice says "নমুনা সংখ্যা". The calculation then stays about 1.8 s
  longer than before (6.1 s; "৳১৪০ বেশি" is on screen for 2.8 s): the voice opens it with "ধরা যাক"
  (suppose), the card carries the notice "নমুনা সংখ্যা · আসল ফলাফল নয়", and its last line says
  "প্যাকেজিং ও ডেলিভারির খরচ বাদ". The banner breathes while the card is held.
- **Ask (16.4-21.0 s).** "১০০ টাকা? তুমি কোনটা করতে?" and the three options again; the button
  "১, ২ বা ৩ কমেন্টে বলো" arrives as the question ends. The voice ends at 20.29 s and the music's
  last chord lands at 20.45 s. Over its 0.55 s ring-out the picture returns to the first frame of
  the hook: the question, the options and the button leave, the dot grid of the hook comes back,
  "ডিজিটাল মার্কেটিংয়ে" comes down with "১০০ টাকা?", and the last frame is the first frame of the
  hook, so the Short loops without a jump.
- **Text and safe area.** No text is smaller than 40 px; that was measured on sample frames
  rendered by the script (229 calls, 77 unique, none shrunk to fit). The one exception in the code
  is the 30 px placeholder for a missing product photo, which is not drawn as long as
  `assets/screen/product_example.jpg` exists. The captions sit at y 1290, 67 % of the height.
  Everything is inside x 70-930, which leaves 150 px on the right for the Shorts buttons.
- **Voice.** Six `voice-02` lines: three new ones (`tts100_hook_twist.mp3`,
  `tts100_boost_pick.mp3`, `tts100_boost_calc.mp3`) and three kept from the previous cut (lines 1,
  4 and 7, under their old names). The script with its timings is in `voice_script_bn.md`. The
  files have been measured, not listened to. The four lines of the previous cut that are no
  longer used (`tts100_line2.mp3`, `tts100_line3.mp3`, `tts100_line5.mp3`, `tts100_line6.mp3`)
  stay in `outputs/`.
- The 100-taka minimum for a boost was not found on a Meta page: the pages found say that the
  minimum varies by country, objective and currency. The user says that 100 taka works on their
  page, so the video keeps that figure and claims nothing more.

#### The twenty-second pass (2026-12-10)

The second "claude ai" review of the twenty-first pass asked for a re-cut, and the user asked for
everything to be corrected at once. The video is now 21.4 s long and has four scenes.

- **Hook (0-6.0 s).** "১০০ টাকা?" is whole on the first frame, in the middle of the frame, and
  moves up in 0.9 s. "কী করবে?" follows, then the three options as large chips: "১ বুস্ট",
  "২ পোস্ট", "৩ অ্যাড". The twist is on screen at 1.55 s, "আমি হলে এখনই / খরচ করতাম না", with
  "এখনই" in lime and underlined as it is spoken. Nothing is crossed out any more, so the line
  cannot be read as "never boost". The answer follows at 4.0 s, "শুধু জেতা পোস্টে বুস্ট", and
  option 1 is marked as the voice says "বুস্ট". The answer therefore comes after 6 s, not after
  14 s.
- **Screen (6.0-9.3 s).** The prompt is typed in 0.5 s and sent; post 1 arrives in detail (its
  photo is larger than before), posts 2 and 3 as two compact tiles with their photo, number and
  name. The review asked for less to read here, so the tiles carry no text of the post. There is
  no row of facts and no step chip.
- **Boost (9.3-16.8 s).** The chart (sample numbers: 12/4, 8/1 and 3/0 inbox/orders) stays for
  3.2 s, post 1 is picked and the pill "১০০ টাকা বুস্ট" goes to it. Then the before/after
  calculation. The bag sells at 200 taka and costs the shop 120, so "১০০" is only the budget.
  Before the boost 4 orders leave ৳320 (800 - 480). The step that was missing is now on screen,
  "১০০ টাকা বুস্টে আরও ৩টি অর্ডার": an assumption, marked with the info icon, not a result. With
  7 orders ৳460 is left (1400 - 840 - 100), "৳১৪০ বেশি". The footnote says what the example does
  not count: "প্যাকেজিং ও ডেলিভারির খরচ বাদ দেওয়া হয়নি".
- **Ask (16.8-21.4 s).** "১০০ টাকা? তুমি কোনটা করতে?" and the three options again; the button
  "১, ২ বা ৩ কমেন্টে বলো" arrives as the question ends. The voice ends at 20.69 s and the music's
  last chord lands at 20.85 s.
- **Text and safe area.** No text is smaller than 40 px; that was measured on the rendered frames
  (the "১০০" on the small note card was 30 px and is now 40 px). The one exception in the code is
  the 30 px placeholder for a missing product photo, which is not drawn as long as
  `assets/screen/product_example.jpg` exists. The captions sit at y 1290, 67 % of the
  height. Everything is inside x 70-930, which leaves 150 px on the right for the Shorts buttons.
  The tag "উদাহরণ · নমুনা সংখ্যা" is at 16-19 % of the height, under the top icon bar.
- **Voice.** Seven new `voice-02` lines (`outputs/tts100_line1.mp3` ... `tts100_line7.mp3`); the
  script with its timings is in `voice_script_bn.md`. The files have been measured, not listened
  to.
- The 100-taka minimum for a boost was not found on a Meta page: the pages found say that the
  minimum varies by country, objective and currency. The user says that 100 taka works on their
  page, so the video keeps that figure and claims nothing more.

The notes below are the history of the earlier cut (eleventh to twenty-first pass). The spend
scene, the step chips and the ledger of that cut are no longer in the video.

#### Notes of the earlier passes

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
- In the twenty-second pass the video was 21.4 s. The pauses between its seven lines were 0.15,
  0.16, 0.16, 0.18, 0.19 and 0.21 s; the last line was spoken at 16.90-20.69 s, 0.16 s before the
  final music hit, and the picture held for 0.71 s after the voice had finished.
