"""Shared pytest configuration and environment markers for Honeycomb."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

# Ensure all in-repo packages and tools are importable without requiring editable installs
# (while still respecting installed packages if already on sys.path).
for rel in (
    "packages/honeycomb-kv",
    "packages/inkling-v100",
    "packages/q27fuse",
    "packages/q4sfuse",
    "tools",
    "tests/kv_methods",
):
    p = str(REPO_ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)


def _has_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _is_sm70() -> bool:
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        major, minor = torch.cuda.get_device_capability(0)
        return (major, minor) == (7, 0)
    except Exception:
        return False


def _has_vllm() -> bool:
    return importlib.util.find_spec("vllm") is not None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    has_cuda = _has_cuda()
    is_sm70 = _is_sm70()
    has_vllm = _has_vllm()

    skip_gpu = pytest.mark.skip(reason="Requires a CUDA GPU (skipped on CPU-only host)")
    skip_sm70 = pytest.mark.skip(reason="Requires NVIDIA Volta (sm_70 / Tesla V100) GPU")
    skip_vllm = pytest.mark.skip(reason="Requires 1Cat-vLLM installed in the active environment")

    for item in items:
        path_str = str(item.fspath)
        if "/tests/cuda/" in path_str:
            item.add_marker(pytest.mark.gpu)
            if not has_cuda:
                item.add_marker(skip_gpu)
        if "gpu" in item.keywords and not has_cuda:
            item.add_marker(skip_gpu)
        if "sm70" in item.keywords and not is_sm70:
            item.add_marker(skip_sm70)
        if "vllm" in item.keywords and not has_vllm:
            item.add_marker(skip_vllm)
