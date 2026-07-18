"""Offline PatchCore baseline with auditable, numeric-only artifacts.

This module is deliberately not wired into the production inference service.
Importing it does not construct a network or allocate CUDA memory.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch import nn
from torchvision import models, transforms


ARTIFACT_VERSION = "patchcore-baseline-v1"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIG_PATH = PROJECT_ROOT / "configs" / "model_config.yaml"
REQUIRED_ARTIFACTS = (
    "config.json",
    "backbone_weights.npz",
    "memory_bank.npy",
    "model_metadata.json",
    "training_summary.json",
    "manifest.json",
)


class PatchCoreError(RuntimeError):
    """Base error for invalid PatchCore state or artifacts."""


class ModelNotLoadedError(PatchCoreError):
    """Raised when inference is attempted before a model is loaded."""


class ArtifactValidationError(PatchCoreError):
    """Raised when a model directory is incomplete or inconsistent."""


@dataclass(frozen=True)
class PatchCoreConfig:
    config_version: str = "1.0"
    artifact_version: str = ARTIFACT_VERSION
    backbone: str = "resnet18"
    pretrained_weights: str | None = "IMAGENET1K_V1"
    feature_layers: tuple[str, ...] = ("layer2", "layer3")
    input_size: int = 256
    normalization_mean: tuple[float, ...] = (0.485, 0.456, 0.406)
    normalization_std: tuple[float, ...] = (0.229, 0.224, 0.225)
    coreset_sampling_ratio: float = 0.1
    nearest_neighbors: int = 1
    batch_size: int = 8
    device: str = "auto"
    random_seed: int = 42
    gaussian_sigma: float = 4.0
    image_score_method: str = "max_patch_distance"
    minimum_image_size: int = 32
    distance_chunk_size: int = 2048

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> "PatchCoreConfig":
        normalization = raw.get("normalization", {}) or {}
        data = dict(raw)
        data.pop("normalization", None)
        if "mean" in normalization:
            data["normalization_mean"] = tuple(float(x) for x in normalization["mean"])
        if "std" in normalization:
            data["normalization_std"] = tuple(float(x) for x in normalization["std"])
        if "feature_layers" in data:
            data["feature_layers"] = tuple(data["feature_layers"])
        for key in ("normalization_mean", "normalization_std"):
            if key in data:
                data[key] = tuple(float(x) for x in data[key])
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"Unknown PatchCore config keys: {', '.join(unknown)}")
        config = cls(**data)
        config.validate()
        return config

    def validate(self) -> None:
        if self.backbone != "resnet18":
            raise ValueError("Baseline v1 supports backbone=resnet18 only")
        if not self.feature_layers or any(x not in {"layer1", "layer2", "layer3", "layer4"} for x in self.feature_layers):
            raise ValueError("feature_layers must contain valid ResNet layer names")
        if self.input_size < self.minimum_image_size:
            raise ValueError("input_size must be >= minimum_image_size")
        if not 0 < self.coreset_sampling_ratio <= 1:
            raise ValueError("coreset_sampling_ratio must be in (0, 1]")
        if self.nearest_neighbors < 1 or self.batch_size < 1 or self.distance_chunk_size < 1:
            raise ValueError("nearest_neighbors, batch_size and distance_chunk_size must be positive")
        if self.image_score_method != "max_patch_distance":
            raise ValueError("Baseline v1 supports image_score_method=max_patch_distance only")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["normalization"] = {"mean": data.pop("normalization_mean"), "std": data.pop("normalization_std")}
        return data


@dataclass
class PatchCoreInferenceResult:
    model_id: str
    artifact_version: str
    executed: bool
    status: str
    anomaly_score: float | None
    threshold: float | None
    is_anomalous: bool | None
    score_normalization: str
    anomaly_map: np.ndarray | None = field(repr=False)
    heatmap_path: str | None = None
    duration_ms: float = 0.0
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    provisional: bool = False

    def to_dict(self, include_anomaly_map: bool = False) -> dict[str, Any]:
        result = asdict(self)
        anomaly_map = result.pop("anomaly_map")
        result["anomaly_map_shape"] = list(anomaly_map.shape) if anomaly_map is not None else None
        if include_anomaly_map:
            result["anomaly_map"] = anomaly_map.tolist() if anomaly_map is not None else None
        return result


class _ResNetFeatureExtractor(nn.Module):
    def __init__(self, config: PatchCoreConfig, load_pretrained: bool) -> None:
        super().__init__()
        weights = None
        if load_pretrained and config.pretrained_weights:
            try:
                weights = getattr(models.ResNet18_Weights, config.pretrained_weights)
            except AttributeError as exc:
                raise ValueError(f"Unknown ResNet18 weights: {config.pretrained_weights}") from exc
        self.network = models.resnet18(weights=weights)
        self.layers = config.feature_layers
        self._features: dict[str, torch.Tensor] = {}
        self._hooks = [getattr(self.network, name).register_forward_hook(self._capture(name)) for name in self.layers]
        self.network.eval()
        for parameter in self.network.parameters():
            parameter.requires_grad_(False)

    def _capture(self, name: str):
        def hook(_module: nn.Module, _inputs: Any, output: torch.Tensor) -> None:
            self._features[name] = output
        return hook

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        self._features.clear()
        _ = self.network(images)
        if set(self._features) != set(self.layers):
            raise PatchCoreError("Backbone did not emit all configured feature layers")
        target_hw = self._features[self.layers[0]].shape[-2:]
        aligned = []
        for name in self.layers:
            feature = F.avg_pool2d(self._features[name], kernel_size=3, stride=1, padding=1)
            if feature.shape[-2:] != target_hw:
                feature = F.interpolate(feature, size=target_hw, mode="bilinear", align_corners=False)
            aligned.append(feature)
        embedding = torch.cat(aligned, dim=1).permute(0, 2, 3, 1).contiguous()
        return embedding.view(-1, embedding.shape[-1]), (int(target_hw[0]), int(target_hw[1]))


class PatchCoreDetector:
    """Reusable PatchCore loader and single-image inference engine."""

    def __init__(self) -> None:
        self.config: PatchCoreConfig | None = None
        self.model_dir: Path | None = None
        self.model_id: str | None = None
        self.device = torch.device("cpu")
        self.extractor: _ResNetFeatureExtractor | None = None
        self.memory_bank: torch.Tensor | None = None
        self.threshold: float | None = None
        self.provisional = False

    @property
    def is_loaded(self) -> bool:
        return self.extractor is not None and self.memory_bank is not None

    def load_model(self, model_dir: str | Path, device: str = "auto") -> "PatchCoreDetector":
        directory = Path(model_dir).resolve()
        missing = [name for name in REQUIRED_ARTIFACTS if not (directory / name).is_file()]
        if missing:
            raise ArtifactValidationError(f"Missing PatchCore artifacts: {', '.join(missing)}")
        try:
            config_raw = _read_json(directory / "config.json")
            manifest = _read_json(directory / "manifest.json")
            memory_np = np.load(directory / "memory_bank.npy", allow_pickle=False)
        except Exception as exc:
            raise ArtifactValidationError(f"Cannot read PatchCore artifacts in {directory}: {exc}") from exc
        config = PatchCoreConfig.from_mapping(config_raw)
        if config.artifact_version != ARTIFACT_VERSION:
            raise ArtifactValidationError(
                f"Unsupported PatchCore artifact version: {config.artifact_version}"
            )
        if manifest.get("artifact_version") != config.artifact_version:
            raise ArtifactValidationError("Artifact version differs between config and manifest")
        for field_name in ("model_id", "config_digest", "memory_bank_shape", "backbone", "feature_layers"):
            if manifest.get(field_name) is None:
                raise ArtifactValidationError(f"manifest.json is missing required field: {field_name}")
        if list(memory_np.shape) != manifest.get("memory_bank_shape") or memory_np.ndim != 2 or memory_np.shape[0] == 0:
            raise ArtifactValidationError("memory_bank.npy shape is invalid or differs from manifest")
        expected_dimensions = {"layer1": 64, "layer2": 128, "layer3": 256, "layer4": 512}
        expected_embedding_dimension = sum(expected_dimensions[name] for name in config.feature_layers)
        if memory_np.shape[1] != expected_embedding_dimension:
            raise ArtifactValidationError(
                f"memory bank embedding dimension {memory_np.shape[1]} does not match configured layers ({expected_embedding_dimension})"
            )
        if not np.isfinite(memory_np).all():
            raise ArtifactValidationError("memory_bank.npy contains non-finite values")
        expected_digest = manifest.get("config_digest")
        if expected_digest != _json_digest(config.to_dict()):
            raise ArtifactValidationError("config.json digest differs from manifest")
        checksums = manifest.get("artifact_sha256", {})
        for name, expected in checksums.items():
            path = directory / name
            if not path.is_file() or _file_sha256(path) != expected:
                raise ArtifactValidationError(f"Artifact checksum mismatch: {name}")
        resolved_device = resolve_device(device if device != "auto" else config.device)
        extractor = _ResNetFeatureExtractor(config, load_pretrained=False).to(resolved_device).eval()
        try:
            with np.load(directory / "backbone_weights.npz", allow_pickle=False) as archive:
                expected_keys = set(extractor.network.state_dict())
                if set(archive.files) != expected_keys:
                    raise ArtifactValidationError("backbone_weights.npz keys differ from ResNet state dict")
                state_dict = {name: torch.from_numpy(archive[name].copy()) for name in archive.files}
            extractor.network.load_state_dict(state_dict, strict=True)
        except ArtifactValidationError:
            raise
        except Exception as exc:
            raise ArtifactValidationError(f"Cannot restore numeric backbone weights: {exc}") from exc
        threshold_data = _read_json(directory / "threshold.json") if (directory / "threshold.json").is_file() else {}
        self.unload()
        self.config = config
        self.model_dir = directory
        self.model_id = str(manifest["model_id"])
        self.device = resolved_device
        self.extractor = extractor
        self.memory_bank = torch.from_numpy(np.asarray(memory_np, dtype=np.float32)).to(resolved_device)
        self.threshold = float(threshold_data["threshold"]) if threshold_data.get("threshold") is not None else None
        self.provisional = bool(threshold_data.get("provisional", False))
        return self

    def infer(self, image: str | Path | Image.Image) -> PatchCoreInferenceResult:
        if not self.is_loaded or self.config is None or self.model_id is None:
            raise ModelNotLoadedError("PatchCore model is not loaded; call load_model() first")
        started = time.perf_counter()
        pil = load_rgb_image(image, self.config.minimum_image_size)
        original_size = pil.size
        tensor = build_preprocess(self.config)(pil).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            patches, grid_hw = self.extractor(tensor)  # type: ignore[misc]
            distances = nearest_neighbor_distances(patches, self.memory_bank, self.config.nearest_neighbors, self.config.distance_chunk_size)
            patch_map = distances.reshape(1, 1, *grid_hw)
            anomaly_map = F.interpolate(patch_map, size=(original_size[1], original_size[0]), mode="bilinear", align_corners=False)[0, 0]
            anomaly_map = gaussian_blur(anomaly_map, self.config.gaussian_sigma)
            score = float(distances.max().item())
        anomaly_np = anomaly_map.detach().cpu().numpy().astype(np.float32)
        is_anomalous = score > self.threshold if self.threshold is not None else None
        warnings = [] if self.threshold is not None else ["No independently calibrated threshold; no anomaly/normal decision was made."]
        return PatchCoreInferenceResult(
            model_id=self.model_id,
            artifact_version=self.config.artifact_version,
            executed=True,
            status="succeeded",
            anomaly_score=score,
            threshold=self.threshold,
            is_anomalous=is_anomalous,
            score_normalization="raw_euclidean_patch_distance_not_probability",
            anomaly_map=anomaly_np,
            duration_ms=round((time.perf_counter() - started) * 1000, 3),
            warnings=warnings,
            provisional=self.provisional,
        )

    def unload(self) -> None:
        self.extractor = None
        self.memory_bank = None
        self.config = None
        self.model_dir = None
        self.model_id = None
        self.threshold = None
        self.provisional = False

    def health_info(self) -> dict[str, Any]:
        return {
            "loaded": self.is_loaded,
            "model_id": self.model_id,
            "model_dir": str(self.model_dir) if self.model_dir else None,
            "device": str(self.device),
            "memory_bank_shape": list(self.memory_bank.shape) if self.memory_bank is not None else None,
            "artifact_version": self.config.artifact_version if self.config else None,
        }


def resolve_device(requested: str) -> torch.device:
    value = requested.lower()
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    if value.startswith("cuda") and not torch.cuda.is_available():
        raise PatchCoreError("CUDA was requested but is not available")
    try:
        return torch.device(value)
    except RuntimeError as exc:
        raise PatchCoreError(f"Invalid device: {requested}") from exc


def build_preprocess(config: PatchCoreConfig) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((config.input_size, config.input_size), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(config.normalization_mean, config.normalization_std),
    ])


def load_rgb_image(image: str | Path | Image.Image, minimum_size: int) -> Image.Image:
    try:
        if isinstance(image, Image.Image):
            pil = image.copy()
        elif isinstance(image, (str, Path)):
            with Image.open(image) as opened:
                opened.load()
                pil = opened.copy()
        else:
            raise TypeError("image must be a PIL.Image or filesystem path")
        pil = pil.convert("RGB")
    except (OSError, ValueError) as exc:
        raise PatchCoreError(f"Image cannot be decoded: {exc}") from exc
    if min(pil.size) < minimum_size:
        raise PatchCoreError(f"Image dimensions {pil.size} are below minimum {minimum_size}")
    return pil


def nearest_neighbor_distances(
    queries: torch.Tensor, memory_bank: torch.Tensor, neighbors: int = 1, chunk_size: int = 2048
) -> torch.Tensor:
    k = min(neighbors, memory_bank.shape[0])
    outputs = []
    for start in range(0, queries.shape[0], chunk_size):
        distance_matrix = torch.cdist(queries[start : start + chunk_size], memory_bank)
        values = torch.topk(distance_matrix, k=k, largest=False, dim=1).values
        outputs.append(values.mean(dim=1))
    return torch.cat(outputs)


def select_coreset(embeddings: np.ndarray, ratio: float, seed: int) -> np.ndarray:
    """Deterministic greedy k-center coreset selection."""
    count = max(1, min(len(embeddings), math.ceil(len(embeddings) * ratio)))
    if count == len(embeddings):
        return np.arange(len(embeddings), dtype=np.int64)
    data = torch.from_numpy(np.asarray(embeddings, dtype=np.float32))
    generator = torch.Generator().manual_seed(seed)
    first = int(torch.randint(len(data), (1,), generator=generator).item())
    indices = [first]
    min_distances = torch.cdist(data, data[first : first + 1]).squeeze(1)
    for _ in range(1, count):
        index = int(torch.argmax(min_distances).item())
        indices.append(index)
        candidate = torch.cdist(data, data[index : index + 1]).squeeze(1)
        min_distances = torch.minimum(min_distances, candidate)
    return np.asarray(indices, dtype=np.int64)


def gaussian_blur(anomaly_map: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return anomaly_map
    radius = max(1, int(math.ceil(3 * sigma)))
    coordinates = torch.arange(-radius, radius + 1, device=anomaly_map.device, dtype=anomaly_map.dtype)
    kernel = torch.exp(-(coordinates**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    value = anomaly_map[None, None]
    value = F.pad(value, (radius, radius, 0, 0), mode="reflect")
    value = F.conv2d(value, kernel.view(1, 1, 1, -1))
    value = F.pad(value, (0, 0, radius, radius), mode="reflect")
    return F.conv2d(value, kernel.view(1, 1, -1, 1))[0, 0]


def save_heatmap(anomaly_map: np.ndarray, destination: str | Path) -> dict[str, float | str]:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    minimum, maximum = float(anomaly_map.min()), float(anomaly_map.max())
    normalized = (anomaly_map - minimum) / max(maximum - minimum, 1e-12)
    # Compact blue-cyan-yellow-red map without a plotting dependency.
    r = np.clip(1.5 - np.abs(4 * normalized - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * normalized - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * normalized - 1), 0, 1)
    rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
    Image.fromarray(rgb, mode="RGB").save(path)
    return {"path": str(path.resolve()), "raw_min": minimum, "raw_max": maximum, "visualization_normalization": "per_image_min_max"}


def load_config(path: str | Path) -> PatchCoreConfig:
    import yaml
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("PatchCore config must be a mapping")
    return PatchCoreConfig.from_mapping(raw)


def get_patchcore_status(model_dir: str | Path | None = None) -> dict[str, Any]:
    configured_enabled = True
    if model_dir is None:
        configured = _configured_patchcore()
        configured_enabled = bool(configured.get("enabled", True))
        configured_path = configured.get("model_dir")
        if configured_path:
            candidate = Path(str(configured_path))
            model_dir = candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
    directory = Path(model_dir).resolve() if model_dir else None
    missing = [name for name in REQUIRED_ARTIFACTS if directory and not (directory / name).is_file()]
    if not configured_enabled:
        message = "PatchCore is disabled in configs/model_config.yaml; offline artifacts are not used by production."
    elif directory and not missing:
        message = "Offline PatchCore artifact is available but not connected to production inference."
    else:
        message = "No complete offline PatchCore artifact selected."
    return {
        "patchcore_available": bool(configured_enabled and directory and directory.is_dir() and not missing),
        "anomaly_used": False,
        "anomaly_detector_used": None,
        "anomaly_score": None,
        "anomaly_level": None,
        "heatmap_path": None,
        "model_dir": str(directory) if directory else None,
        "message": message,
    }


def load_model(model_dir: str | Path, device: str = "auto") -> PatchCoreDetector:
    return PatchCoreDetector().load_model(model_dir, device)


def infer_anomaly(image: str | Path | Image.Image, detector: PatchCoreDetector) -> dict[str, Any]:
    return detector.infer(image).to_dict()


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _configured_patchcore() -> dict[str, Any]:
    if not MODEL_CONFIG_PATH.is_file():
        return {}
    with MODEL_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    models_config = raw.get("models", {}) if isinstance(raw, dict) else {}
    value = models_config.get("patchcore", {}) if isinstance(models_config, dict) else {}
    return value if isinstance(value, dict) else {}


def _json_digest(value: dict[str, Any]) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
