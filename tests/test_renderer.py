import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import render_cta_short as renderer  # noqa: E402


class RendererSmokeTests(unittest.TestCase):
    def test_bengali_and_mixed_script_lines_are_shaped(self) -> None:
        samples = (
            "দাম জানতে, ‘দাম’ লিখুন।",
            "‘DM করুন’—এরপর কী?",
            "তোমার পোস্টের CTA কী?",
        )
        for text in samples:
            with self.subTest(text=text):
                parts, width = renderer.shaped_line(text, 38)
                self.assertGreater(width, 0)
                self.assertTrue(parts)
                self.assertTrue(all(mask.getbbox() for mask, _advance in parts))

    def test_opening_and_final_frames_have_valid_canvas_and_content(self) -> None:
        for time in (0, renderer.DURATION - 1 / renderer.FPS):
            with self.subTest(time=time):
                frame = renderer.render_frame(time)
                self.assertEqual(frame.shape, (renderer.H, renderer.W, 3))
                self.assertEqual(frame.dtype, np.uint8)
                self.assertGreater(float(frame.mean()), 3.0)
                self.assertGreater(int(frame.max()), 200)

    def test_subtitle_beats_change_at_scene_boundaries(self) -> None:
        self.assertIn("এরপর", renderer.subtitle_for_time(0.0))
        self.assertIn("দাম", renderer.subtitle_for_time(3.5))
        self.assertIn("CTA", renderer.subtitle_for_time(8.2))


if __name__ == "__main__":
    unittest.main()
