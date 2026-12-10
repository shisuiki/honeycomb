"""CPU-only unit tests for Honeycomb package metadata, configs, and adaptive spec_k controllers."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGES = {
    "honeycomb-kv": ("honeycomb_kv", "honeycomb_kv:register", False),
    "inkling-v100": ("inkling_v100", "inkling_v100:register", True),
    "q27fuse": ("q27fuse", "q27fuse:register", True),
    "q4sfuse": ("q4sfuse", "q4sfuse:register", True),
}


@pytest.mark.parametrize("pkg_dir,spec", list(PACKAGES.items()))
def test_pyproject_metadata_and_entrypoints(pkg_dir: str, spec: tuple[str, str, bool]) -> None:
    module_name, entry_target, has_cuda = spec
    pyproject = REPO_ROOT / "packages" / pkg_dir / "pyproject.toml"
    assert pyproject.is_file(), f"Missing {pyproject}"

    data = tomllib.loads(pyproject.read_text())
    assert data["project"]["name"] == pkg_dir
    ep = data["project"]["entry-points"]["vllm.general_plugins"]
    assert ep[module_name] == entry_target

    if has_cuda:
        pkg_data = data["tool"]["setuptools"]["package-data"][module_name]
        assert "csrc/*.cu" in pkg_data and "csrc/*.cuh" in pkg_data
        csrc_dir = REPO_ROOT / "packages" / pkg_dir / module_name / "csrc"
        cu_files = list(csrc_dir.glob("*.cu"))
        assert len(cu_files) > 0, f"No .cu kernels found in {csrc_dir}"
        build_sh = REPO_ROOT / "packages" / pkg_dir / "build.sh"
        assert build_sh.is_file(), f"Missing AOT build script {build_sh}"


def test_package_imports_on_cpu() -> None:
    for pkg_dir, (mod_name, _, _) in PACKAGES.items():
        mod = __import__(mod_name)
        assert hasattr(mod, "register"), f"{pkg_dir} missing register()"


def test_q4s_config_detection() -> None:
    from q4sfuse.profile import is_q4s_config

    q4s_cfg = SimpleNamespace(
        architectures=["Qwen4MoeForConditionalGeneration"],
        model_type="qwen4_moe",
        text_config=SimpleNamespace(model_type="qwen4_moe_text", hidden_size=2048),
    )
    assert is_q4s_config(q4s_cfg)

    q4s_text_only = SimpleNamespace(
        architectures=["Qwen4MoeForCausalLM"],
        model_type="qwen4_moe",
    )
    assert is_q4s_config(q4s_text_only)

    non_q4s = SimpleNamespace(
        architectures=["Qwen3_5ForCausalLM"],
        model_type="qwen3_5",
        text_config=SimpleNamespace(model_type="qwen3_5_text", hidden_size=5120),
    )
    assert not is_q4s_config(non_q4s)


def test_q4s_spec_k_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    from q4sfuse import spec_k

    monkeypatch.setenv("Q4S_SPEC_K", "off")
    assert spec_k.config() is None
    assert spec_k.k_for(12, 7, None) == 7

    monkeypatch.setenv("Q4S_SPEC_K", "7@1,5@2,4@9,3@13")
    cfg = spec_k.config()
    assert cfg == [(1, 7), (2, 5), (9, 4), (13, 3)]
    assert spec_k.k_for(1, 7, cfg) == 7
    assert spec_k.k_for(2, 7, cfg) == 5
    assert spec_k.k_for(8, 7, cfg) == 5
    assert spec_k.k_for(9, 7, cfg) == 4
    assert spec_k.k_for(12, 7, cfg) == 4
    assert spec_k.k_for(13, 7, cfg) == 3
    assert spec_k.k_for(16, 7, cfg) == 3
    # Clamping against server max K
    assert spec_k.k_for(1, 5, cfg) == 5

    rngs = spec_k.ranges(cfg, K=7, max_reqs=16)
    assert rngs == [(7, 1, 1), (5, 2, 8), (4, 9, 12), (3, 13, 16)]


def test_q27_spec_k_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    from q27fuse import spec_k

    monkeypatch.delenv("Q27_SPEC_K", raising=False)
    assert spec_k.config() is None

    monkeypatch.setenv("Q27_SPEC_K", "5@1,3@4,2@17")
    cfg = spec_k.config()
    assert cfg == [(1, 5), (4, 3), (17, 2)]
    assert spec_k.k_for(1, 5, cfg) == 5
    assert spec_k.k_for(3, 5, cfg) == 5
    assert spec_k.k_for(4, 5, cfg) == 3
    assert spec_k.k_for(16, 5, cfg) == 3
    assert spec_k.k_for(17, 5, cfg) == 2

    # Legacy colon syntax "k:n"
    monkeypatch.setenv("Q27_SPEC_K", "3:8")
    cfg_legacy = spec_k.config()
    assert spec_k.k_for(1, 5, cfg_legacy) == 5
    assert spec_k.k_for(8, 5, cfg_legacy) == 3


def test_inkling_spec_k_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    from inkling_v100 import spec_k

    monkeypatch.setenv("INKLING_SPEC_K", "0")
    assert spec_k.spec_k_config() is None
    assert spec_k.k_for(4, 7, None) == 7

    monkeypatch.setenv("INKLING_SPEC_K", "7@1,5@2,3@4")
    cfg = spec_k.spec_k_config()
    assert cfg == [(1, 7), (2, 5), (4, 3)]
    assert spec_k.k_for(1, 7, cfg) == 7
    assert spec_k.k_for(2, 7, cfg) == 5
    assert spec_k.k_for(4, 7, cfg) == 3
    assert spec_k.k_for(16, 7, cfg) == 3


@pytest.mark.parametrize(
    "script",
    [
        "tools/vllm_aot_warmup.py",
        "tools/v100-ops/v100_health_guard.py",
        "tools/v100-ops/v100_mem_scrub.py",
        "tools/v100-ops/v100_power_balance.py",
    ],
)
def test_ops_cli_help_runs_on_cpu(script: str) -> None:
    p = REPO_ROOT / script
    assert p.is_file()
    res = subprocess.run(
        [sys.executable, str(p), "--help"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert res.returncode == 0, f"{script} --help failed:\n{res.stderr}"
    assert "usage:" in res.stdout.lower()


def test_no_microbenchmarks_left_in_tools() -> None:
    tools_dir = REPO_ROOT / "tools"
    assert not (tools_dir / "v100_sm_split_bench").exists()
    for pkg in ("inkling-v100", "q27fuse", "q4sfuse"):
        pkg_tools = REPO_ROOT / "packages" / pkg / "tools"
        if pkg_tools.exists():
            leftover = [p.name for p in pkg_tools.glob("test_*.py")] + [
                p.name for p in pkg_tools.glob("bench_*.py")
            ]
            assert not leftover, f"Test/bench scripts still in {pkg_tools}: {leftover}"
