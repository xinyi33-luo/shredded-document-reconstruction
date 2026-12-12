"""Small correctness checks; these are not ancient-book benchmark results."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from .assembly import assemble
from .common import Fragment, inverse, load_fragments, raster, rotation, translation
from .evaluation import evaluate
from .generate_fragments import generate, partition
from .matching import Match, pair_candidates, placement_stats


class PipelineTests(unittest.TestCase):
    def test_cli_scripts_and_modules_start(self):
        directory = Path(__file__).resolve().parent
        for name in ("generate_fragments", "run_experiment", "run_dataset", "evaluation"):
            for command, cwd in (
                ([sys.executable, str(directory / f"{name}.py"), "--help"], directory),
                ([sys.executable, "-m", f"irregular_reconstruction.{name}", "--help"], directory.parent),
            ):
                with self.subTest(command=command):
                    result = subprocess.run(command, cwd=cwd, capture_output=True, timeout=30)
                    self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
                    self.assertIn(b"usage:", result.stdout)

    def test_quarter_turn_pixel_coordinates(self):
        values = np.arange(35).reshape(5, 7)
        yy, xx = np.indices(values.shape)
        points = np.column_stack((xx.ravel(), yy.ravel(), np.ones(values.size, dtype=int)))
        for k in range(4):
            turned = np.rot90(values, k)
            coordinates = points @ rotation(values.shape, k).T
            np.testing.assert_array_equal(turned[coordinates[:, 1], coordinates[:, 0]], values.ravel())

    def test_connected_partition_and_reproducibility(self):
        from scipy.ndimage import label
        labels, count = partition((70, 90), 9, 23, 0.3)
        np.testing.assert_array_equal(labels, partition((70, 90), 9, 23, 0.3)[0])
        self.assertTrue((labels >= 0).all())
        self.assertEqual(len(np.unique(labels)), count)
        for i in range(count):
            self.assertEqual(label(labels == i)[1], 1)

    def test_generation_roundtrip_and_evaluation_gauge(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            rgb = np.random.default_rng(8).integers(0, 256, (60, 80, 3), dtype=np.uint8)
            Image.fromarray(rgb).save(folder / "input.png")
            output = folder / "data"
            generate(folder / "input.png", output, pieces=6, max_size=100, rotations="quarter")
            pieces = load_fragments(output / "fragments")
            truth = json.loads((output / "evaluation" / "ground_truth.json").read_text())
            poses = {key: np.array(value) for key, value in truth["poses"].items()}
            restored = np.zeros_like(rgb)
            coverage = np.zeros(rgb.shape[:2], dtype=int)
            for piece in pieces:
                patch, mask, x, y = raster(piece, poses[piece.id])
                region = np.s_[y:y + mask.shape[0], x:x + mask.shape[1]]
                restored[region][mask] = patch[mask]
                coverage[region] += mask
            np.testing.assert_array_equal(restored, rgb)
            self.assertTrue(np.all(coverage == 1))
            gauge = translation(-33, 71) @ rotation((1, 1), 1)
            predictions = {key: gauge @ value for key, value in poses.items()}
            metrics, _ = evaluate(pieces, predictions, truth)
            self.assertTrue(metrics["exact_reconstruction"])
            self.assertEqual(metrics["pixel_correspondence_accuracy"], 1)
            self.assertEqual(metrics["adjacency_recall"], 1)
            predictions.pop(next(iter(predictions)))
            partial, _ = evaluate(pieces, predictions, truth)
            self.assertFalse(partial["exact_reconstruction"])
            self.assertLess(partial["placed_fraction"], 1)
            with self.assertRaises(FileExistsError):
                generate(folder / "input.png", output)

    def test_fft_matches_direct_contacts_and_recovers_wavy_seam(self):
        height, width = 35, 40
        yy, xx = np.indices((height, width))
        seam = 20 + np.rint(5 * np.sin(yy * 0.65))
        masks = [xx < seam, xx >= seam]
        rgb = np.full((height, width, 3), 128, dtype=np.uint8)
        pieces, poses = [], []
        for i, mask in enumerate(masks):
            y, x = np.nonzero(mask)
            x0, y0 = int(x.min()), int(y.min())
            local = mask[y0:y.max() + 1, x0:x.max() + 1]
            patch = rgb[y0:y.max() + 1, x0:x.max() + 1].copy()
            patch[~local] = 0
            k = i
            pieces.append(Fragment(str(i), np.rot90(patch, k), np.rot90(local, k)))
            poses.append(translation(x0, y0) @ inverse(rotation(local.shape, k)))
        matches = pair_candidates(*pieces, top_k=4, min_contact=5)
        correct = inverse(poses[0]) @ poses[1]
        self.assertTrue(any(np.array_equal(match.transform, correct) for match in matches))
        for match in matches:
            overlap, contact, _ = placement_stats(raster(pieces[0], np.eye(3, dtype=int)),
                                                   raster(pieces[1], match.transform))
            self.assertEqual(overlap, 0)
            self.assertEqual(contact, match.contact)
        forward = next(match for match in matches if np.array_equal(match.transform, correct))
        reverse = Match(forward.source, forward.target, inverse(correct), forward.score,
                        forward.contact, forward.color_mse)
        result, status = assemble(pieces, [forward, reverse])
        self.assertEqual(status["status"], "complete")
        np.testing.assert_array_equal(inverse(result["0"]) @ result["1"], correct)

    def test_overlap_candidates_do_not_force_placement(self):
        rgb = np.ones((10, 10, 3), dtype=np.uint8)
        pieces = [Fragment(str(i), rgb.copy(), np.ones((10, 10), bool)) for i in range(2)]
        bad = Match("0", "1", np.eye(3, dtype=int), 100.0, 10, 0.0)
        _, status = assemble(pieces, [bad])
        self.assertEqual(status["status"], "partial")
        self.assertEqual(status["placed_count"], 1)


if __name__ == "__main__":
    unittest.main()
