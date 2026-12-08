from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from enactive.training.sft.distributed_preflight import (
    _gather_contracts_before_process_group,
    assert_distributed_launch_consistency,
    build_launch_contract,
    launch_contract_digest,
    launch_contract_mismatches,
)


CONFIG_ENV_KEYS = (
    "MODEL_CONFIG_FILE",
    "DATASET_CONFIG_FILE",
    "TRAIN_RUNTIME_CONFIG_FILE",
    "ACCELERATE_CONFIG",
)
LAUNCH_ENV = {
    "NUM_NODES": "2",
    "NODE_RANK": "0",
    "NUM_GPUS_PER_NODE": "1",
    "MAIN_NODE_IP": "10.119.162.77",
    "MASTER_PORT": "29500",
    "ENACTIVE_PREFLIGHT_PORT": "29501",
    "OUTPUT_DIR": "/data/enactive/pi05-run",
    "ENACTIVE_NCCL_TRANSPORT": "auto",
}


def _repo(tmp_path: Path, monkeypatch) -> Path:
    repo = tmp_path / "repo"
    (repo / "enactive").mkdir(parents=True)
    (repo / "scripts/entrypoints/train").mkdir(parents=True)
    (repo / "enactive/model.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "scripts/entrypoints/train/train.sh").write_text("true\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")
    (repo / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    for key in CONFIG_ENV_KEYS:
        path = repo / f"{key.lower()}.yaml"
        path.write_text(f"kind: {key}\n", encoding="utf-8")
        monkeypatch.setenv(key, str(path))
    for key, value in LAUNCH_ENV.items():
        monkeypatch.setenv(key, value)
    return repo


def test_launch_contract_hashes_source_configs_runtime_and_launch(tmp_path, monkeypatch) -> None:
    repo = _repo(tmp_path, monkeypatch)
    first = build_launch_contract(repo)
    second = build_launch_contract(repo)

    assert first == second
    assert launch_contract_digest(first) == launch_contract_digest(second)
    assert first["source"]["file_count"] == 4
    assert all(value["state"] == "present" for value in first["configs"].values())


def test_launch_contract_reports_source_and_config_drift(tmp_path, monkeypatch) -> None:
    repo = _repo(tmp_path, monkeypatch)
    reference = build_launch_contract(repo)
    (repo / "enactive/model.py").write_text("VALUE = 2\n", encoding="utf-8")
    model_config = Path(os.environ["MODEL_CONFIG_FILE"])
    model_config.write_text("kind: changed\n", encoding="utf-8")
    monkeypatch.setenv("NODE_RANK", "1")
    changed = build_launch_contract(repo)

    mismatches = launch_contract_mismatches([reference, changed])
    assert "rank 1 differs from rank 0 in source" in mismatches
    assert "rank 1 differs from rank 0 in configs" in mismatches


def test_launch_contract_rejects_unset_shared_values(tmp_path, monkeypatch) -> None:
    repo = _repo(tmp_path, monkeypatch)
    monkeypatch.delenv("OUTPUT_DIR")
    contract = build_launch_contract(repo)

    mismatches = launch_contract_mismatches([contract, contract])
    assert any("unset node-local launch values: OUTPUT_DIR" in message for message in mismatches)


def test_launch_contract_allows_node_local_paths_interfaces_and_hcas_to_differ(
    tmp_path,
    monkeypatch,
) -> None:
    repo = _repo(tmp_path, monkeypatch)
    monkeypatch.setenv("NCCL_SOCKET_IFNAME", "=bond0.45")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "bond0.45")
    monkeypatch.setenv("NCCL_IB_HCA", "=mlx5_2:1,mlx5_3:1")
    monkeypatch.setenv("ENACTIVE_NCCL_RDMA_SUMMARY", "auto:200Gb/s:InfiniBand:2-port")
    first = build_launch_contract(repo)

    monkeypatch.setenv("NODE_RANK", "1")
    monkeypatch.setenv("OUTPUT_DIR", "/scratch/enactive/pi05-run")
    monkeypatch.setenv("NCCL_SOCKET_IFNAME", "=eno2")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "eno2")
    monkeypatch.setenv("NCCL_IB_HCA", "=mlx5_alt:1")
    monkeypatch.setenv("ENACTIVE_NCCL_RDMA_SUMMARY", "auto:400Gb/s:InfiniBand:1-port")
    second = build_launch_contract(repo)

    assert launch_contract_digest(first) == launch_contract_digest(second)
    assert launch_contract_mismatches([first, second]) == []


def test_launch_contract_rejects_heterogeneous_gpu_counts(tmp_path, monkeypatch) -> None:
    repo = _repo(tmp_path, monkeypatch)
    first = build_launch_contract(repo)
    first["node"]["launch"]["NUM_GPUS_PER_NODE"] = "2"
    first_peer = deepcopy(first)
    second = deepcopy(first)
    second["node"]["launch"].update(
        {"NODE_RANK": "1", "NUM_GPUS_PER_NODE": "1", "OUTPUT_DIR": "/node-1/run"}
    )
    second["node"]["hostname"] = "node-1"

    mismatches = launch_contract_mismatches([first, first_peer, second])

    assert any("heterogeneous NUM_GPUS_PER_NODE is unsupported" in item for item in mismatches)


def test_launch_contract_rejects_inconsistent_values_within_one_node(
    tmp_path,
    monkeypatch,
) -> None:
    repo = _repo(tmp_path, monkeypatch)
    first = build_launch_contract(repo)
    first["shared_launch"]["NUM_NODES"] = "1"
    first["node"]["launch"]["NUM_GPUS_PER_NODE"] = "2"
    second = deepcopy(first)
    second["node"]["network"]["NCCL_SOCKET_IFNAME"] = "=unexpected0"

    mismatches = launch_contract_mismatches([first, second])

    assert any("disagrees with other processes on node 0" in item for item in mismatches)


def test_launch_contract_rejects_incompatible_automatic_network_fabrics(
    tmp_path,
    monkeypatch,
) -> None:
    repo = _repo(tmp_path, monkeypatch)
    monkeypatch.setenv("ENACTIVE_NCCL_RDMA_SUMMARY", "auto:200Gb/s:InfiniBand:2-port")
    first = build_launch_contract(repo)
    monkeypatch.setenv("NODE_RANK", "1")
    monkeypatch.setenv("OUTPUT_DIR", "/node-1/run")
    monkeypatch.setenv("ENACTIVE_NCCL_RDMA_SUMMARY", "auto:200Gb/s:Ethernet:2-port")
    second = build_launch_contract(repo)

    mismatches = launch_contract_mismatches([first, second])

    assert any("automatic NCCL fabric selection is incompatible" in item for item in mismatches)
    assert any("ENACTIVE_NCCL_TRANSPORT=tcp" in item for item in mismatches)


def test_single_process_preflight_runs_without_launcher_environment(tmp_path, monkeypatch) -> None:
    repo = _repo(tmp_path, monkeypatch)
    for key in (*CONFIG_ENV_KEYS, *LAUNCH_ENV, "RANK", "WORLD_SIZE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("enactive.training.sft.distributed_preflight.dist.is_initialized", lambda: False)

    contract = assert_distributed_launch_consistency(repo)

    assert contract["source"]["file_count"] == 4


def test_preinit_contract_gather_uses_dedicated_tcp_store(
    tmp_path,
    monkeypatch,
) -> None:
    repo = _repo(tmp_path, monkeypatch)
    first = build_launch_contract(repo)
    second = deepcopy(first)
    second["node"]["hostname"] = "node-1"
    second["node"]["launch"].update(
        {"NODE_RANK": "1", "OUTPUT_DIR": "/node-1/run"}
    )
    second["node"]["network"].update(
        {
            "NCCL_SOCKET_IFNAME": "=fabric1",
            "NCCL_IB_HCA": "=mlx5_alt:1",
            "ENACTIVE_NCCL_RDMA_SUMMARY": "auto:400Gb/s:InfiniBand:1-port",
        }
    )
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "2")
    calls = {}

    class FakeStore:
        def __init__(self):
            self.values = {"contract/1": json.dumps(second).encode("utf-8")}

        def set(self, key, value):
            self.values[key] = value.encode("utf-8")

        def wait(self, keys, timeout):
            calls.setdefault("waits", []).append((list(keys), timeout.total_seconds()))

        def get(self, key):
            return self.values[key]

    def fake_tcp_store(host, port, world_size, is_master, timeout, *, wait_for_workers):
        calls["constructor"] = (
            host,
            port,
            world_size,
            is_master,
            timeout.total_seconds(),
            wait_for_workers,
        )
        return FakeStore()

    monkeypatch.setattr(
        "enactive.training.sft.distributed_preflight.dist.TCPStore",
        fake_tcp_store,
    )

    gathered = _gather_contracts_before_process_group(first, timeout_seconds=17)

    assert gathered == [first, second]
    assert calls["constructor"] == ("10.119.162.77", 29501, 2, True, 17.0, True)
    assert calls["waits"] == [
        (["contract/0", "contract/1"], 17.0),
        (["contract_read/0", "contract_read/1"], 17.0),
    ]
    assert launch_contract_mismatches(gathered) == []


@pytest.mark.parametrize("launcher", [
    "train_enactive.sh", "train_conditioned_generator.sh", "train_video_vit_distill.sh",
])
def test_train_launcher_rejects_implicit_multinode_master_port(launcher: str) -> None:
    repo = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env.update(
        {
            "NUM_NODES": "2",
            "NODE_RANK": "0",
            "NUM_GPUS_PER_NODE": "8",
            "MAIN_NODE_IP": "10.119.162.77",
            "OUTPUT_DIR": "/tmp/enactive-preflight-test",
        }
    )
    env.pop("MASTER_PORT", None)
    env.pop("MAIN_NODE_PORT", None)

    completed = subprocess.run(
        ["bash", str(repo / "scripts/entrypoints/train" / launcher)],
        cwd=repo,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 1
    assert "requires the same explicit MASTER_PORT" in completed.stderr


@pytest.mark.parametrize("launcher", [
    "train_enactive.sh", "train_conditioned_generator.sh", "train_video_vit_distill.sh",
])
def test_train_launcher_rejects_invalid_gpu_count(launcher: str) -> None:
    repo = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env.update({"NUM_NODES": "1", "NUM_GPUS_PER_NODE": "0"})

    completed = subprocess.run(
        ["bash", str(repo / "scripts/entrypoints/train" / launcher)],
        cwd=repo,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 1
    assert "NUM_GPUS_PER_NODE must be a positive integer" in completed.stderr


@pytest.mark.parametrize("nodes,rank", [(1, 0), (4, 0), (4, 3)])
def test_distillation_launcher_keeps_its_entrypoint_after_shared_setup(tmp_path, nodes, rank) -> None:
    repo = Path(__file__).resolve().parents[2]
    launch_dir = tmp_path / "scripts/entrypoints/train"
    launch_dir.mkdir(parents=True)
    for name in ("train_enactive.sh", "train_video_vit_distill.sh"):
        (launch_dir / name).write_text((repo / "scripts/entrypoints/train" / name).read_text())
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    accelerate = tmp_path / "capture-accelerate"
    accelerate.write_text('#!/bin/bash\nprintf \'%s\\0\' "$@" > "$CAPTURE_ARGS"\n')
    accelerate.chmod(0o755)
    capture = tmp_path / "args.bin"
    runtime = tmp_path / "runtime.yaml"
    runtime.write_text("training:\n  per_device_train_batch_size: 2\n  gradient_accumulation_steps: 3\n")
    config = tmp_path / "accelerate.yaml"
    config.write_text(f"distributed_type: MULTI_GPU\nnum_machines: {nodes}\nnum_processes: {nodes * 2}\n")
    env = {
        **os.environ, "ACCELERATE_BIN": str(accelerate), "CAPTURE_ARGS": str(capture),
        "STUDENT_MODEL_CONFIG_FILE": str(repo / "scripts/configs/models/enactive_tiny__smoke.yaml"),
        "TRAIN_RUNTIME_CONFIG_FILE": str(runtime), "ACCELERATE_CONFIG": str(config),
        "OUTPUT_DIR": str(tmp_path / "output"), "TRAIN_SCRIPT": "distill.py",
        "NUM_NODES": str(nodes), "NODE_RANK": str(rank), "NUM_GPUS_PER_NODE": "2",
        "CUDA_VISIBLE_DEVICES": "0,1", "MAIN_NODE_IP": "192.0.2.1",
        "MASTER_PORT": "23456", "ENACTIVE_PREFLIGHT_PORT": "23457",
    }

    subprocess.run(["bash", str(launch_dir / "train_video_vit_distill.sh")],
                   env=env, check=True, capture_output=True, text=True)

    args = capture.read_bytes().decode().rstrip("\0").split("\0")
    assert args[0] == "launch"
    generated = Path(env["OUTPUT_DIR"]) / "resolved_configs/accelerate.yaml"
    assert args[args.index("--config_file") + 1] == str(generated)
    assert args[args.index("--accelerate_config_path") + 1] == str(generated)
    assert args[args.index("--gradient_accumulation_steps") + 1] == "3"
    assert yaml.safe_load(generated.read_text())["mixed_precision"] == "no"
    assert args[args.index("--main_process_port") + 1] == "23456"
    assert "distill.py" in args
    assert "--teacher_model_config_path" in args
    assert "--student_model_config_path" in args
    if nodes > 1:
        assert args[args.index("--machine_rank") + 1] == str(rank)
        assert args[args.index("--main_process_ip") + 1] == "192.0.2.1"
    else:
        assert "--machine_rank" not in args


@pytest.mark.parametrize("nodes", [2, 3])
def test_train_launcher_automatically_selects_multinode_topology(tmp_path, nodes) -> None:
    repo = Path(__file__).resolve().parents[2]
    accelerate = tmp_path / "capture-accelerate"
    accelerate.write_text('#!/bin/bash\nprintf \'%s\\0\' "$@" > "$CAPTURE_ARGS"\n')
    accelerate.chmod(0o755)
    capture = tmp_path / "args.bin"
    env = os.environ.copy()
    for key in ("ACCELERATE_CONFIG", "RESUME_CHECKPOINT", "BATCH_SIZE", "GRADIENT_ACCUMULATION", "TRAIN_SCRIPT"):
        env.pop(key, None)
    env.update({
        "ACCELERATE_BIN": str(accelerate), "CAPTURE_ARGS": str(capture),
        "INIT_CHECKPOINT": str(repo / "enactive/evaluation/diagnostics/fixtures/smoke/checkpoint"),
        "MODEL_CONFIG_FILE": str(repo / "scripts/configs/models/enactive_tiny__smoke.yaml"),
        "TRAIN_RUNTIME_CONFIG_FILE": str(repo / "scripts/configs/runtime/smoke__cpu.yaml"),
        "DATASET_CONFIG_FILE": str(repo / "scripts/configs/data/smoke__tiny_navigation__h4.yaml"),
        "OUTPUT_DIR": str(tmp_path / "output"),
        "NUM_NODES": str(nodes), "NODE_RANK": str(nodes - 1), "NUM_GPUS_PER_NODE": "8",
        "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7", "MAIN_NODE_IP": "192.0.2.1",
        "MASTER_PORT": "23456", "ENACTIVE_PREFLIGHT_PORT": "23457", "ENACTIVE_NCCL_TRANSPORT": "tcp",
    })

    completed = subprocess.run(
        ["bash", str(repo / "scripts/entrypoints/train/train_enactive.sh")],
        cwd=repo, env=env, capture_output=True, text=True, timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    args = capture.read_bytes().decode().rstrip("\0").split("\0")
    preset = repo / f"scripts/configs/runtime/accelerate/ds_zero2_g{nodes * 8}_multinode.yaml"
    assert args[0] == "launch"
    assert args[args.index("--init") + 1] == env["INIT_CHECKPOINT"]
    assert "--resume_from_checkpoint" not in args
    generated = Path(env["OUTPUT_DIR"]) / "resolved_configs/accelerate.yaml"
    assert args[args.index("--config_file") + 1] == str(generated)
    assert args[args.index("--accelerate_config_path") + 1] == str(generated)
    assert args[args.index("--gradient_accumulation_steps") + 1] == "1"
    assert args[args.index("--machine_rank") + 1] == str(nodes - 1)
    assert args[args.index("--main_process_ip") + 1] == "192.0.2.1"
    assert args[args.index("--main_process_port") + 1] == "23456"
    assert str(repo / "scripts/entrypoints/train/train_enactive.py") in args
    topology = yaml.safe_load(preset.read_text())
    assert (topology["num_machines"], topology["num_processes"]) == (nodes, nodes * 8)
    actual = yaml.safe_load(generated.read_text())
    assert actual["distributed_type"] == "DEEPSPEED"
    assert actual["mixed_precision"] == "no"
    assert actual["deepspeed_config"]["gradient_accumulation_steps"] == "auto"
    assert actual["deepspeed_config"]["train_micro_batch_size_per_gpu"] == "auto"


def test_train_launcher_rejects_preflight_port_collision() -> None:
    repo = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env.update(
        {
            "NUM_NODES": "1",
            "NUM_GPUS_PER_NODE": "1",
            "CUDA_VISIBLE_DEVICES": "0",
            "MASTER_PORT": "29500",
            "ENACTIVE_PREFLIGHT_PORT": "29500",
        }
    )

    completed = subprocess.run(
        ["bash", str(repo / "scripts/entrypoints/train/train_enactive.sh")],
        cwd=repo,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 1
    assert "distinct from MASTER_PORT" in completed.stderr


def test_train_launcher_tolerates_failed_route_probe(tmp_path) -> None:
    repo = Path(__file__).resolve().parents[2]
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_ip = fake_bin / "ip"
    fake_ip.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    fake_ip.chmod(0o755)
    missing_accelerate = tmp_path / "missing-accelerate.yaml"
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{fake_bin}:{env['PATH']}",
            "NUM_NODES": "2",
            "NODE_RANK": "0",
            "NUM_GPUS_PER_NODE": "8",
            "MAIN_NODE_IP": "10.119.162.77",
            "MASTER_PORT": "29500",
            "OUTPUT_DIR": str(tmp_path / "output"),
            "INIT_CHECKPOINT": "some-policy",
            "ACCELERATE_CONFIG": str(missing_accelerate),
            "NCCL_IB_HCA": "mlx5_2",
        }
    )

    completed = subprocess.run(
        ["bash", str(repo / "scripts/entrypoints/train/train_enactive.sh")],
        cwd=repo,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 1
    assert f"Missing accelerate config: {missing_accelerate}" in completed.stderr


def test_train_launcher_tcp_fallback_skips_invalid_hca(tmp_path) -> None:
    repo = Path(__file__).resolve().parents[2]
    missing_accelerate = tmp_path / "missing-accelerate.yaml"
    env = os.environ.copy()
    env.update(
        {
            "NUM_NODES": "2",
            "NODE_RANK": "0",
            "NUM_GPUS_PER_NODE": "8",
            "MAIN_NODE_IP": "10.119.162.77",
            "MASTER_PORT": "29500",
            "OUTPUT_DIR": str(tmp_path / "output"),
            "INIT_CHECKPOINT": "some-policy",
            "ACCELERATE_CONFIG": str(missing_accelerate),
            "ENACTIVE_NCCL_TRANSPORT": "tcp",
            "NCCL_IB_HCA": "=not-a-real-hca:1",
        }
    )

    completed = subprocess.run(
        ["bash", str(repo / "scripts/entrypoints/train/train_enactive.sh")],
        cwd=repo,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 1
    assert f"Missing accelerate config: {missing_accelerate}" in completed.stderr
    assert "NCCL_IB_HCA selects an unavailable port" not in completed.stderr


@pytest.mark.parametrize(("machines", "processes", "message"), [
    (2, 16, "Accelerate topology does not match this launch"),
    (2, 15, "accelerate.num_processes: must be divisible by accelerate.num_machines"),
    (2, 0, "accelerate.num_processes: must be a positive integer"),
    (False, 16, "accelerate.num_machines: must be a positive integer"),
])
def test_train_launcher_rejects_accelerate_topology_mismatch(tmp_path, machines, processes, message) -> None:
    repo = Path(__file__).resolve().parents[2]
    accelerate_config = tmp_path / "accelerate.yaml"
    accelerate_config.write_text(
        yaml.safe_dump({"distributed_type": "MULTI_GPU", "num_machines": machines, "num_processes": processes}),
        encoding="utf-8",
    )
    env = os.environ.copy()
    env.update(
        {
            "NUM_NODES": "2",
            "NODE_RANK": "0",
            "NUM_GPUS_PER_NODE": "4",
            "CUDA_VISIBLE_DEVICES": "0,1,2,3",
            "MAIN_NODE_IP": "trainer-head.cluster",
            "MASTER_PORT": "29500",
            "OUTPUT_DIR": str(tmp_path / "output"),
            "INIT_CHECKPOINT": "some-policy",
            "ACCELERATE_CONFIG": str(accelerate_config),
            "ACCELERATE_BIN": "/bin/false",
            "ENACTIVE_NCCL_TRANSPORT": "tcp",
        }
    )

    completed = subprocess.run(
        ["bash", str(repo / "scripts/entrypoints/train/train_enactive.sh")],
        cwd=repo,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 1
    assert message in completed.stderr
    assert not (tmp_path / "output/resolved_configs/accelerate.yaml").exists()


def test_train_launcher_rejects_too_few_visible_cuda_devices() -> None:
    repo = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env.update(
        {
            "NUM_NODES": "1",
            "NUM_GPUS_PER_NODE": "4",
            "CUDA_VISIBLE_DEVICES": "0,1",
        }
    )

    completed = subprocess.run(
        ["bash", str(repo / "scripts/entrypoints/train/train_enactive.sh")],
        cwd=repo,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 1
    assert "exposes 2 devices, fewer than NUM_GPUS_PER_NODE=4" in completed.stderr


def test_train_launcher_selects_fastest_active_ib_and_roce_ports(tmp_path) -> None:
    repo = Path(__file__).resolve().parents[2]
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_ip = fake_bin / "ip"
    fake_ip.write_text(
        "#!/bin/sh\n"
        "case \"$*\" in\n"
        "  '-o addr show scope global') "
        "echo '2: enp134s0f0 inet 10.42.0.10/24 scope global enp134s0f0' ;;\n"
        "  '-o route get 10.42.0.10') "
        "echo 'local 10.42.0.10 dev lo src 10.42.0.10' ;;\n"
        "  *) exit 1 ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    fake_ip.chmod(0o755)
    fake_getent = fake_bin / "getent"
    fake_getent.write_text(
        "#!/bin/sh\n"
        "echo '10.42.0.10 STREAM trainer-head.cluster'\n",
        encoding="utf-8",
    )
    fake_getent.chmod(0o755)
    fake_ibstat = fake_bin / "ibstat"
    fake_ibstat.write_text(
        "#!/bin/sh\n"
        "if [ \"$1\" = '-l' ]; then\n"
        "  printf 'mlx5_fast\\nmlx5_slow\\n'\n"
        "elif [ \"$#\" -eq 2 ]; then\n"
        "  echo 'State: Active'\n"
        "elif [ \"$1\" = 'mlx5_fast' ]; then\n"
        "  printf 'Port 1:\\n  State: Active\\n  Rate: 400\\n  Port GUID: 0x01\\n  Link layer: InfiniBand\\n'\n"
        "  printf 'Port 2:\\n  State: Active\\n  Rate: 400\\n  Port GUID: 0x02\\n  Link layer: Ethernet\\n'\n"
        "else\n"
        "  printf 'Port 1:\\n  State: Active\\n  Rate: 200\\n  Port GUID: 0x03\\n  Link layer: InfiniBand\\n'\n"
        "fi\n",
        encoding="utf-8",
    )
    fake_ibstat.chmod(0o755)
    fake_accelerate = fake_bin / "accelerate"
    fake_accelerate.write_text(
        "#!/bin/sh\n"
        "printf 'NCCL_SOCKET_IFNAME=%s\\n' \"$NCCL_SOCKET_IFNAME\"\n"
        "printf 'NCCL_IB_HCA=%s\\n' \"$NCCL_IB_HCA\"\n"
        "printf 'NCCL_IB_DISABLE=%s\\n' \"${NCCL_IB_DISABLE:-}\"\n"
        "printf 'ENACTIVE_NCCL_RDMA_SUMMARY=%s\\n' \"$ENACTIVE_NCCL_RDMA_SUMMARY\"\n",
        encoding="utf-8",
    )
    fake_accelerate.chmod(0o755)
    accelerate_config = tmp_path / "accelerate.yaml"
    accelerate_config.write_text(
        "distributed_type: MULTI_GPU\nnum_machines: 2\nnum_processes: 2\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    for key in (
        "NCCL_SOCKET_IFNAME",
        "GLOO_SOCKET_IFNAME",
        "NCCL_IB_HCA",
        "NCCL_IB_DISABLE",
        "ENACTIVE_NCCL_RDMA_SUMMARY",
    ):
        env.pop(key, None)
    env.update(
        {
            "PATH": f"{fake_bin}:{env['PATH']}",
            "ACCELERATE_BIN": str(fake_accelerate),
            "INIT_CHECKPOINT": "some-policy",
            "ACCELERATE_CONFIG": str(accelerate_config),
            "NUM_NODES": "2",
            "NODE_RANK": "0",
            "NUM_GPUS_PER_NODE": "1",
            "CUDA_VISIBLE_DEVICES": "0",
            "MAIN_NODE_IP": "trainer-head.cluster",
            "MASTER_PORT": "29500",
            "OUTPUT_DIR": str(tmp_path / "output"),
            "NCCL_IB_DISABLE": "1",
        }
    )

    completed = subprocess.run(
        ["bash", str(repo / "scripts/entrypoints/train/train_enactive.sh")],
        cwd=repo,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "NCCL_SOCKET_IFNAME==enp134s0f0" in completed.stdout
    assert "NCCL_IB_HCA==mlx5_fast:1" in completed.stdout
    assert "NCCL_IB_DISABLE=" in completed.stdout
    assert "NCCL_IB_DISABLE=1" not in completed.stdout
    assert "ENACTIVE_NCCL_RDMA_SUMMARY=auto:400Gb/s:InfiniBand:1-port" in completed.stdout
