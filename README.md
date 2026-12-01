# Bangla CTA clarity — 2D animation

A short, silent vertical preview showing how one concrete instruction can replace a vague “DM করুন” CTA. The mock product is illustrative; the animation makes no conversion or sales claim. The MP4 is for review, not an upload-ready voiced cut.

## Render locally

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/render_cta_short.py --output out/cta-clarity-preview.mp4
```

The renderer makes a 10.8-second, 1080 × 1920, 30 fps H.264 MP4. It shapes Bangla text with HarfBuzz and FreeType, so it does not depend on Pillow's optional RAQM support. Original vector illustrations and the Hind Siliguri font license are in `assets/`.

Run the smoke tests with `.venv/bin/python -m unittest discover -s tests`.

See [`docs/brief-01-cta-clarity.md`](docs/brief-01-cta-clarity.md) for the creative direction and beat sheet. Generated files under `out/` are intentionally ignored by Git; review the preview before deciding on a source-code PR.
