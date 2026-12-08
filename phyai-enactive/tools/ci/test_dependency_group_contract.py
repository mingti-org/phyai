from __future__ import annotations

from pathlib import Path

from packaging.requirements import Requirement

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[2]


def _included_groups(entries: list) -> set[str]:
    return {
        str(entry["include-group"])
        for entry in entries
        if isinstance(entry, dict) and "include-group" in entry
    }


def test_gpu_model_dependencies_reach_training_inference_and_eval() -> None:
    payload = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    groups = payload["dependency-groups"]

    assert "flash-attn==2.8.2" in groups["gpu-model"]
    assert "gpu-model" in _included_groups(groups["train"])
    assert _included_groups(groups["inference"]) == {"gpu-model", "inference-server"}
    assert _included_groups(groups["eval"]) == {"inference"}


def test_cpu_inference_server_group_excludes_cuda_model_packages() -> None:
    payload = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    server = payload["dependency-groups"]["inference-server"]

    assert all(not str(entry).startswith("flash-attn") for entry in server)


def test_navigation_client_owns_media_dependencies_without_a_model_stack() -> None:
    payload = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    client = payload["dependency-groups"]["navigation-client"]

    assert not _included_groups(client)
    assert all(any(str(entry).startswith(name) for entry in client) for name in ("av==", "fastapi>=", "uvicorn>="))
    assert not any(str(entry).startswith(("torch", "transformers", "flash-attn")) for entry in client)


def test_evtbench_group_locks_the_trackvla_lab_and_bullet_sdk() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    group = project["dependency-groups"]["evtbench"]
    assert _included_groups(group) == {"navigation-client"}
    assert {entry for entry in group if isinstance(entry, str)} == {
        "habitat-sim==0.3.1", "habitat-lab==0.3.1", "simple-pid==2.0.1",
    }
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    packages = {entry["name"]: entry for entry in lock["package"]}
    native = packages["habitat-sim"]
    assert native["version"] == "0.3.1"
    assert (ROOT / native["source"]["directory"] / "hatch_build.py").is_file()
    lab = project["tool"]["uv"]["sources"]["habitat-lab"]
    assert lab["rev"] in packages["habitat-lab"]["source"]["git"]
    assert lab["subdirectory"] == "habitat-lab"


def test_builtin_image_runtimes_share_the_headless_opencv_provider() -> None:
    payload = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    groups = payload["dependency-groups"]

    runtime_dependencies = (
        payload["project"]["dependencies"],
        groups["navigation-client"],
        groups["ci-cpu"],
        groups["droid"],
    )
    for dependencies in runtime_dependencies:
        providers = {
            Requirement(entry).name
            for entry in dependencies
            if isinstance(entry, str) and entry.startswith("opencv-")
        }
        assert providers == {"opencv-python-headless"}


def test_cpu_ci_installs_trajectory_studio_materialization_dependency() -> None:
    payload = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    ci_cpu = payload["dependency-groups"]["ci-cpu"]

    assert "imageio-ffmpeg>=0.5.1" in ci_cpu


def test_arx_hdf5_recordings_are_supported_in_rl_and_cpu_ci() -> None:
    groups = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["dependency-groups"]
    for group in ("rl", "ci-cpu"):
        assert any(isinstance(entry, str) and Requirement(entry).name == "h5py" for entry in groups[group])


def test_cpu_ci_installs_the_inductor_cpp_build_dependency() -> None:
    payload = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert "setuptools" in payload["dependency-groups"]["ci-cpu"]


def test_sentencepiece_processor_reload_has_protobuf_in_runtime_and_cpu_ci() -> None:
    payload = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    for dependencies in (payload["project"]["dependencies"], payload["dependency-groups"]["ci-cpu"]):
        assert any(str(entry).startswith("protobuf>=") for entry in dependencies)


def test_orbax_checkpoint_reader_is_an_optional_cpu_import_dependency() -> None:
    payload = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    groups = payload["dependency-groups"]
    import_dependencies = groups["checkpoint-import"]
    assert any(str(entry).startswith("orbax-checkpoint") for entry in import_dependencies)
    assert not _included_groups(import_dependencies)
    assert not any(str(entry).startswith(("flash-attn", "deepspeed")) for entry in import_dependencies)
    assert not any(str(entry).startswith(("orbax-checkpoint", "jax")) for entry in payload["project"]["dependencies"])
    for name in ("train", "inference", "inference-server", "eval"):
        assert "checkpoint-import" not in _included_groups(groups[name])


def test_openpi_jax_gpu_selects_the_local_cuda_plugin_only_for_reference_runs() -> None:
    groups = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["dependency-groups"]
    assert _included_groups(groups["openpi-jax-gpu"]) == {"checkpoint-import", "openpi-reference"}
    assert "jax[cuda12-local]==0.6.2; sys_platform == 'linux' and platform_machine == 'x86_64'" in groups["openpi-jax-gpu"]
    for name in ("checkpoint-import", "ci-cpu", "ci-gpu", "train", "openpi-reference"):
        assert "openpi-jax-gpu" not in _included_groups(groups[name])


def test_openpi_reference_uses_scoped_metadata_without_replacing_model_dependencies() -> None:
    payload = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    groups = payload["dependency-groups"]
    assert groups["openpi-reference"] == ["rlinf-openpi==0.1.1"]
    metadata = [entry for entry in payload["tool"]["uv"]["dependency-metadata"] if entry["name"] == "rlinf-openpi"]
    assert len(metadata) == 1
    assert metadata[0]["version"] == "0.1.1"
    dependencies = metadata[0]["requires-dist"]
    for requirement in (
        "torch==2.8.0",
        "transformers==4.57.1",
        "jax==0.6.2",
        "orbax-checkpoint==0.11.22",
    ):
        assert requirement in dependencies
    assert not any(
        entry.startswith(("rlinf-transformer-openpi", "lerobot", "gym-aloha")) for entry in dependencies
    )
    client_metadata = [
        entry for entry in payload["tool"]["uv"]["dependency-metadata"] if entry["name"] == "openpi-client"
    ]
    assert len(client_metadata) == 1
    assert client_metadata[0]["version"] == "0.1.2"
    assert "numpy>=1.26" in client_metadata[0]["requires-dist"]
    for name in ("ci-cpu", "train", "inference", "inference-server", "eval", "maniskill"):
        assert "openpi-reference" not in _included_groups(groups[name])


def test_maniskill_runtime_is_a_repository_owned_optional_group() -> None:
    payload = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    groups = payload["dependency-groups"]
    maniskill = groups["maniskill"]

    assert "rl" in _included_groups(maniskill)
    assert any(str(entry).startswith("mani_skill @ git+") for entry in maniskill)
    assert any(str(entry).startswith("sapien==3.0.1") for entry in maniskill)
    assert not any("Enactive-envs" in str(entry) for entry in maniskill)


def test_maniskill_tensorflow_and_transformers_share_a_compatible_keras_api() -> None:
    payload = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    maniskill = payload["dependency-groups"]["maniskill"]

    assert "tensorflow-graphics" in maniskill
    assert "tensorflow==2.20.0" in maniskill
    assert "tf-keras>=2.20,<2.21" in maniskill
    for name in ("ci-cpu", "inference-server"):
        assert not any(str(entry).startswith(("tensorflow", "tf-keras")) for entry in payload["dependency-groups"][name])
