"""Fixed training runner contract and registry; production adapters are stubs in 12D-1."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


class RunnerError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class TrainingRunnerV1(ABC):
    adapter_id: str
    task_type: str
    model_family: str

    @abstractmethod
    def validate_environment(self) -> None: ...

    @abstractmethod
    def validate_config(self, config: dict[str, Any]) -> None: ...

    @abstractmethod
    def verify_dataset(self, manifest: dict[str, Any]) -> None: ...

    @abstractmethod
    def prepare(self, context: dict[str, Any]) -> None: ...

    @abstractmethod
    def execute(self, context: dict[str, Any]) -> dict[str, Any]: ...

    @abstractmethod
    def request_cancel(self) -> None: ...

    @abstractmethod
    def cleanup(self) -> None: ...

    @abstractmethod
    def collect_result(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class RunnerDescriptor:
    adapter_id: str
    task_type: str
    model_family: str
    contract_available: bool = True
    runner_available: bool = False
    environment_ready: bool = False


PRODUCTION_RUNNERS: dict[tuple[str, str], RunnerDescriptor] = {
    ("detection", "yolo"): RunnerDescriptor("yolo-v1", "detection", "yolo", runner_available=True, environment_ready=True),
    ("segmentation", "deeplabv3plus"): RunnerDescriptor("deeplabv3plus-v1", "segmentation", "deeplabv3plus", runner_available=True, environment_ready=True),
    ("anomaly_detection", "patchcore"): RunnerDescriptor("patchcore-v1", "anomaly_detection", "patchcore", runner_available=True, environment_ready=True),
}


def registry(test_mode: bool = False, test_adapter_enabled: bool = False) -> dict[tuple[str, str], RunnerDescriptor]:
    result = dict(PRODUCTION_RUNNERS)
    if test_mode and test_adapter_enabled:
        result[("test", "controlled")] = RunnerDescriptor(
            "controlled-test-v1", "test", "controlled", runner_available=True, environment_ready=True
        )
    return result


def resolve(task_type: str, model_family: str, *, test_mode: bool = False,
            test_adapter_enabled: bool = False) -> RunnerDescriptor:
    descriptor = registry(test_mode, test_adapter_enabled).get((task_type, model_family))
    if descriptor is None:
        raise RunnerError("WORKER_CAPABILITY_MISMATCH", "adapter is not in the fixed registry")
    if not descriptor.runner_available:
        raise RunnerError("TRAINING_RUNNER_NOT_IMPLEMENTED", "production runner is not implemented in 12D-1")
    return descriptor
