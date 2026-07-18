"""Offline tests for the PatchCore baseline; synthetic images test flow only."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_engine.anomaly.patchcore_detector import (  # noqa: E402
    ArtifactValidationError,
    ModelNotLoadedError,
    PatchCoreConfig,
    PatchCoreDetector,
    save_heatmap,
    select_coreset,
)
from scripts.train_patchcore import audit_training_dataset, build_artifact  # noqa: E402


class PatchCoreBaselineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = Path(tempfile.mkdtemp(prefix="patchcore-test-"))
        cls.dataset = cls.temp / "dataset"
        cls.good = cls.dataset / "train" / "good"
        cls.good.mkdir(parents=True)
        rng = np.random.default_rng(7)
        for index in range(3):
            base = np.tile(np.linspace(70, 170, 64, dtype=np.float32), (64, 1))
            noise = rng.normal(0, 3, (64, 64))
            rgb = np.stack([base + noise + index, base + noise, base + noise - index], axis=-1)
            Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(cls.good / f"normal_{index}.png")
        cls.config = PatchCoreConfig(
            pretrained_weights=None,
            input_size=64,
            batch_size=2,
            coreset_sampling_ratio=0.25,
            gaussian_sigma=1.0,
            minimum_image_size=32,
            distance_chunk_size=64,
        )
        cls.audit = audit_training_dataset(cls.dataset, cls.config.minimum_image_size)
        cls.config_path = cls.temp / "test_config.yaml"
        cls.config_path.write_text(json.dumps(cls.config.to_dict()), encoding="utf-8")
        cls.model_dir = build_artifact(cls.config, cls.audit, cls.temp / "models", "synthetic-flow-only", "cpu")
        cls.test_image = cls.temp / "local_anomaly.png"
        image = Image.open(cls.good / "normal_0.png").copy()
        ImageDraw.Draw(image).rectangle((24, 24, 40, 40), fill=(255, 0, 0))
        image.save(cls.test_image)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.temp, ignore_errors=True)

    def test_dataset_audit_and_dry_run_inputs(self) -> None:
        self.assertEqual(self.audit["training_image_count"], 3)
        self.assertEqual(len(self.audit["training_data_digest"]), 64)

    def test_training_cli_dry_run_creates_no_artifact(self) -> None:
        output = self.temp / "dry-run-models"
        completed = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts" / "train_patchcore.py"), "--config", str(self.config_path), "--dataset-root", str(self.dataset), "--output-dir", str(output), "--model-id", "must-not-exist", "--dry-run"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("Dry run succeeded", completed.stdout)
        self.assertFalse((output / "must-not-exist").exists())

    def test_empty_good_directory_rejected(self) -> None:
        root = self.temp / "empty"
        (root / "train" / "good").mkdir(parents=True, exist_ok=True)
        with self.assertRaises(ValueError):
            audit_training_dataset(root, 32)

    def test_corrupt_image_identified(self) -> None:
        root = self.temp / "corrupt"
        good = root / "train" / "good"
        good.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.good / "normal_0.png", good / "valid.png")
        (good / "broken.png").write_bytes(b"not an image")
        with self.assertRaisesRegex(ValueError, "Corrupt images"):
            audit_training_dataset(root, 32)

    def test_non_image_is_skipped(self) -> None:
        marker = self.good / "README.txt"
        marker.write_text("approved normal images only", encoding="utf-8")
        try:
            audit = audit_training_dataset(self.dataset, 32)
            self.assertIn("train/good/README.txt", audit["skipped_non_images"])
        finally:
            marker.unlink()

    def test_duplicate_rejected(self) -> None:
        duplicate = self.good / "duplicate.png"
        shutil.copy2(self.good / "normal_0.png", duplicate)
        try:
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                audit_training_dataset(self.dataset, 32)
        finally:
            duplicate.unlink()

    def test_coreset_ratio(self) -> None:
        values = np.arange(80, dtype=np.float32).reshape(20, 4)
        indices = select_coreset(values, 0.25, 42)
        self.assertEqual(len(indices), 5)
        self.assertEqual(len(set(indices.tolist())), 5)

    def test_artifacts_and_manifest(self) -> None:
        expected = {"config.json", "backbone_weights.npz", "memory_bank.npy", "coreset_indices.npy", "model_metadata.json", "training_summary.json", "threshold.json", "manifest.json"}
        self.assertTrue(expected.issubset({path.name for path in self.model_dir.iterdir()}))
        manifest = json.loads((self.model_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["training_image_count"], 3)
        self.assertEqual(manifest["memory_bank_shape"][0], manifest["coreset_size"])
        self.assertIn("artifact_sha256", manifest)

    def test_reload_cpu_inference_and_stability(self) -> None:
        detector = PatchCoreDetector().load_model(self.model_dir, "cpu")
        first = detector.infer(self.test_image)
        second = detector.infer(self.test_image)
        self.assertAlmostEqual(first.anomaly_score, second.anomaly_score, places=6)
        self.assertTrue(np.array_equal(first.anomaly_map, second.anomaly_map))
        self.assertEqual(first.anomaly_map.shape, (64, 64))
        self.assertIsNone(first.threshold)
        self.assertIsNone(first.is_anomalous)
        self.assertIn("not_probability", first.score_normalization)

    def test_heatmap_matches_source_size(self) -> None:
        result = PatchCoreDetector().load_model(self.model_dir, "cpu").infer(self.test_image)
        path = self.temp / "heatmap.png"
        metadata = save_heatmap(result.anomaly_map, path)
        with Image.open(path) as image:
            self.assertEqual(image.size, (64, 64))
        self.assertIn("raw_min", metadata)
        self.assertIn("raw_max", metadata)

    def test_inference_before_load_fails(self) -> None:
        with self.assertRaises(ModelNotLoadedError):
            PatchCoreDetector().infer(self.test_image)

    def test_corrupt_artifact_fails_checksum(self) -> None:
        copied = self.temp / "corrupt-model"
        shutil.copytree(self.model_dir, copied)
        bank = np.load(copied / "memory_bank.npy", allow_pickle=False)
        bank[0, 0] += 1
        np.save(copied / "memory_bank.npy", bank, allow_pickle=False)
        with self.assertRaisesRegex(ArtifactValidationError, "checksum"):
            PatchCoreDetector().load_model(copied, "cpu")

    def test_existing_model_not_overwritten(self) -> None:
        with self.assertRaises(FileExistsError):
            build_artifact(self.config, self.audit, self.temp / "models", "synthetic-flow-only", "cpu")

    def test_inference_cli_writes_standard_outputs(self) -> None:
        output = self.temp / "cli-output"
        completed = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts" / "infer_patchcore.py"), "--model-dir", str(self.model_dir), "--image", str(self.test_image), "--output-dir", str(output), "--device", "cpu", "--save-heatmap", "--save-json"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertTrue(payload["executed"])
        self.assertIsNone(payload["is_anomalous"])
        self.assertTrue(Path(payload["anomaly_map_path"]).is_file())
        self.assertTrue(Path(payload["heatmap_path"]).is_file())

    @unittest.skipUnless(__import__("torch").cuda.is_available(), "CUDA not available")
    def test_cuda_load_and_inference(self) -> None:
        result = PatchCoreDetector().load_model(self.model_dir, "cuda").infer(self.test_image)
        self.assertTrue(result.executed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
