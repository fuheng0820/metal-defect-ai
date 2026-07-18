"""Contract tests for the PatchCore reviewed-dataset builder."""

from __future__ import annotations

import copy
import hashlib
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.utils.paths import DATABASE_PATH  # noqa: E402
from scripts.build_patchcore_dataset import build_dataset, load_dataset_config  # noqa: E402


class PatchCoreDatasetProtocolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="patchcore-dataset-v1-")
        self.root = Path(self.temporary.name)
        self.images = self.root / "images"
        self.images.mkdir()
        self.output = self.root / "versions"
        config = load_dataset_config(PROJECT_ROOT / "configs" / "patchcore_dataset.yaml")
        config["readiness"] = {
            "minimum_train_good": 1, "minimum_validation_good": 1,
            "minimum_validation_anomaly": 1, "minimum_test_good": 1,
            "minimum_test_anomaly": 1,
        }
        self.config_path = self.root / "config.yaml"
        self.config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        self.original_model_state = self._model_state()

    def tearDown(self) -> None:
        self.assertEqual(self.original_model_state, self._model_state(), "dataset audit must not change model registry or active model")
        self.temporary.cleanup()

    def _model_state(self) -> list[tuple[str, int, str]]:
        if not DATABASE_PATH.exists():
            return []
        connection = sqlite3.connect(f"{DATABASE_PATH.resolve().as_uri()}?mode=ro", uri=True)
        try:
            return connection.execute("SELECT id, is_active, status FROM models ORDER BY id").fetchall()
        finally:
            connection.close()

    def image(self, name: str, seed: int, *, size: tuple[int, int] = (64, 64), solid: int | None = None) -> Path:
        path = self.images / name
        if solid is None:
            array = np.random.default_rng(seed).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
        else:
            array = np.full((size[1], size[0], 3), solid, dtype=np.uint8)
        Image.fromarray(array, mode="RGB").save(path)
        return path

    def sample(self, sample_id: str, path: Path, *, label: str = "good", split: str | None = None, **updates: object) -> dict[str, object]:
        value: dict[str, object] = {
            "sample_id": sample_id, "source_type": "manually_verified_normal" if label == "good" else "manually_verified_anomaly",
            "source_dataset": "controlled-line-a", "source_path": path.relative_to(self.root).as_posix(),
            "label": label, "label_scope": "whole_image", "review_status": "confirmed",
            "reviewer_reference": f"REV-{sample_id}", "material_type": "steel", "process_type": "cold_rolling",
            "batch_id": f"BATCH-{sample_id}", "asset_role": "original_image", "split": split,
            "license": {"status": "internal_authorized", "redistribution": "forbidden"},
        }
        value.update(updates)
        return value

    def run_build(self, samples: list[dict[str, object]], **options: object) -> dict[str, object]:
        manifest = self.root / f"source-{len(list(self.root.glob('source-*.json')))}.json"
        manifest.write_text(json.dumps({"samples": samples}), encoding="utf-8")
        return build_dataset(manifest, self.output, config_path=self.config_path, dry_run=True, allow_warnings=True, **options)

    def test_review_scope_exclusion_quality_and_artifact_rules(self) -> None:
        good = self.image("good.png", 1)
        tiny = self.image("tiny.png", 2, size=(16, 16))
        overlay = self.image("result_overlay.png", 3)
        warning = self.image("warning.png", 4, solid=128)
        samples = [
            self.sample("GOOD", good, split="train"),
            self.sample("FALSE_POSITIVE_BOX", good, label_scope="defect_instance", reviewer_reference="REV-FP"),
            self.sample("UNRESOLVED", good, review_status="unresolved"),
            self.sample("REJECTED", good, review_status="rejected"),
            self.sample("QUALITY_REJECT", tiny),
            self.sample("WARNING", warning),
            self.sample("OVERLAY", overlay, asset_role="result_overlay"),
            self.sample("SYNTHETIC", good, source_type="synthetic_test"),
            self.sample("UNREVIEWED", good, source_type="production_unreviewed"),
        ]
        result = self.run_build(samples)
        by_id = {item["sample_id"]: item for item in result["records"]}
        self.assertEqual(by_id["GOOD"]["inclusion_status"], "included")
        self.assertIn("GOOD_REQUIRES_WHOLE_IMAGE_MANUAL_CONFIRMATION", by_id["FALSE_POSITIVE_BOX"]["exclusion_reasons"])
        self.assertIn("HUMAN_REVIEW_NOT_TRACEABLE", by_id["UNRESOLVED"]["exclusion_reasons"])
        self.assertIn("HUMAN_REVIEW_NOT_TRACEABLE", by_id["REJECTED"]["exclusion_reasons"])
        self.assertIn("QUALITY_REJECT", by_id["QUALITY_REJECT"]["exclusion_reasons"])
        self.assertEqual(by_id["WARNING"]["quality_status"], "warning")
        self.assertGreaterEqual(result["summary"]["counts"]["quality_warning_samples"], 1)
        self.assertIn("NOT_UNCONTAMINATED_ORIGINAL_IMAGE", by_id["OVERLAY"]["exclusion_reasons"])
        self.assertIn("SYNTHETIC_TEST_NOT_FORMAL_DATA", by_id["SYNTHETIC"]["exclusion_reasons"])
        self.assertIn("SOURCE_NOT_REVIEWED", by_id["UNREVIEWED"]["exclusion_reasons"])

    def test_hash_duplicate_near_duplicate_and_group_isolation(self) -> None:
        original = self.image("a.png", 10)
        exact = self.images / "a-copy.png"
        exact.write_bytes(original.read_bytes())
        near = self.images / "a-near.png"
        with Image.open(original) as image:
            array = np.array(image)
        array[0, 0, 0] ^= 1
        Image.fromarray(array).save(near)
        batch_a = self.image("batch-a.png", 11)
        batch_b = self.image("batch-b.png", 12)
        before = hashlib.sha256(original.read_bytes()).hexdigest()
        result = self.run_build([
            self.sample("ORIGINAL", original), self.sample("EXACT", exact), self.sample("NEAR", near),
            self.sample("BATCH_A", batch_a, batch_id="SHARED-BATCH"),
            self.sample("BATCH_B", batch_b, batch_id="SHARED-BATCH"),
        ])
        by_id = {item["sample_id"]: item for item in result["records"]}
        self.assertRegex(by_id["ORIGINAL"]["sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(by_id["ORIGINAL"]["duplicate_group"], by_id["EXACT"]["duplicate_group"])
        self.assertEqual(by_id["ORIGINAL"]["leakage_group"], by_id["NEAR"]["leakage_group"])
        self.assertEqual(by_id["BATCH_A"]["split"], by_id["BATCH_B"]["split"])
        self.assertEqual(hashlib.sha256(original.read_bytes()).hexdigest(), before, "source image must remain unchanged")
        self.assertEqual(sum(item["inclusion_status"] == "included" for item in (by_id["ORIGINAL"], by_id["EXACT"])), 1)

    def test_conflicting_group_split_is_excluded(self) -> None:
        left, right = self.image("left.png", 21), self.image("right.png", 22)
        result = self.run_build([
            self.sample("LEFT", left, split="train", batch_id="ONE-BATCH"),
            self.sample("RIGHT", right, split="validation", batch_id="ONE-BATCH"),
        ])
        self.assertEqual(len(result["summary"]["leakage_conflicts"]), 1)
        self.assertTrue(all("LEAKAGE_GROUP_SPLIT_CONFLICT" in item["exclusion_reasons"] for item in result["records"]))
        self.assertFalse(any(result["summary"]["readiness"].values()))

    def test_missing_metadata_and_unknown_public_license_are_explicit(self) -> None:
        image = self.image("public.png", 30)
        public = self.sample(
            "PUBLIC", image, label="anomaly", split="validation", source_type="public_dataset",
            source_dataset="public-steel", license=None,
        )
        missing = self.sample("MISSING", image, source_dataset="", material_type="unknown", process_type="unknown")
        result = self.run_build([public, missing], link_mode="reference")
        by_id = {item["sample_id"]: item for item in result["records"]}
        self.assertEqual(by_id["PUBLIC"]["license"]["status"], "license_unknown")
        self.assertIn("PUBLIC_DATASET_LICENSE_UNKNOWN", by_id["PUBLIC"]["warnings"])
        self.assertTrue(any(value.startswith("MISSING_METADATA:") for value in by_id["MISSING"]["warnings"]))
        self.assertIn("REQUIRED_CONTEXT_METADATA_MISSING", by_id["MISSING"]["exclusion_reasons"])
        copied = self.run_build([public], link_mode="copy")
        self.assertIn("PUBLIC_DATA_LICENSE_BLOCKS_COPY", copied["records"][0]["exclusion_reasons"])

    def test_readiness_states_are_independent_and_summary_is_correct(self) -> None:
        specifications = [
            ("TG", "good", "train", 40), ("VG", "good", "validation", 41),
            ("VA", "anomaly", "validation", 42), ("XG", "good", "test", 43),
            ("XA", "anomaly", "test", 44),
        ]
        samples = [self.sample(name, self.image(f"{name}.png", seed), label=label, split=split) for name, label, split, seed in specifications]
        result = self.run_build(samples)
        self.assertEqual(result["summary"]["counts"]["included"], 5)
        self.assertEqual(result["summary"]["readiness"], {
            "ready_for_training": True,
            "ready_for_threshold_calibration": True,
            "ready_for_independent_test": True,
        })
        without_test = self.run_build(samples[:3])
        self.assertTrue(without_test["summary"]["readiness"]["ready_for_training"])
        self.assertTrue(without_test["summary"]["readiness"]["ready_for_threshold_calibration"])
        self.assertFalse(without_test["summary"]["readiness"]["ready_for_independent_test"])

    def test_dry_run_writes_nothing_and_frozen_version_is_immutable(self) -> None:
        image = self.image("freeze.png", 50)
        sample = self.sample("FREEZE", image, split="train")
        dry = self.run_build([sample])
        self.assertTrue(dry["dry_run"])
        self.assertFalse(self.output.exists(), "dry-run must not create output_root")
        manifest = self.root / "freeze-source.json"
        manifest.write_text(json.dumps({"samples": [sample]}), encoding="utf-8")
        version = "patchcore-v1-20260713-deadbeef"
        built = build_dataset(manifest, self.output, config_path=self.config_path, version=version, link_mode="reference", allow_warnings=True)
        destination = Path(built["dataset_dir"])
        self.assertTrue((destination / "FROZEN").is_file())
        self.assertTrue((destination / "manifest.json").is_file())
        self.assertTrue((destination / "manifest.csv").is_file())
        self.assertTrue((destination / "dataset_summary.json").is_file())
        public = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))["samples"][0]
        self.assertNotIn("_resolved_path", public)
        with self.assertRaises(FileExistsError):
            build_dataset(manifest, self.output, config_path=self.config_path, version=version, link_mode="reference", allow_warnings=True, overwrite=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
