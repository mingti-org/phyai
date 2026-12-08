from __future__ import annotations

import json
import os
import pickle
import struct
import subprocess
import sys
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WATCHDOG = PROJECT_ROOT / "scripts/entrypoints/train/watchdog_train.sh"


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)


def _write_torch_state_zip(path: Path, *, payload: bytes | None = None) -> None:
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr(
            "archive/data.pkl",
            payload if payload is not None else pickle.dumps({}, protocol=4),
        )
        archive.writestr("archive/data/0", b"opaque")
        archive.writestr("archive/version", b"3\n")


def _fake_commands(tmp_path: Path) -> tuple[Path, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    tmux_log = tmp_path / "tmux.log"
    _write_executable(bin_dir / "flock", "#!/bin/bash\nexit 0\n")
    _write_executable(
        bin_dir / "tmux",
        """#!/bin/bash
printf '%s\n' "$*" >> "$WATCHDOG_TEST_TMUX_LOG"
printf 'tmux %s\n' "$*" >> "$WATCHDOG_TEST_OPERATION_LOG"
case "${1:-}" in
    has-session|list-panes|capture-pane) exit 0 ;;
    send-keys)
        if [ "${5:-}" = Enter ]; then
            case "$WATCHDOG_TEST_TMUX_LAUNCH" in
                execute) exec env -u WANDB_API_KEY bash -c "$4" ;;
                reject) exit 1 ;;
            esac
        fi
        exit 0
        ;;
    new-session|new-window) printf '%s\n' 'enactive_watchdog_test:0'; exit 0 ;;
esac
exit 0
""",
    )
    _write_executable(
        bin_dir / "pgrep",
        """#!/bin/bash
if [ -f "$WATCHDOG_TEST_RUNNING_MARKER" ]; then
    printf '123 train_enactive.py %s\n' "$OUTPUT_DIR"
    exit 0
fi
exit 1
""",
    )
    _write_executable(
        bin_dir / "sleep",
        """#!/bin/bash
if [ -n "${WATCHDOG_TEST_COMPLETE_ON_WAIT_SOURCE:-}" ] && [ ! -f "$WATCHDOG_TEST_COMPLETE_ON_WAIT_MARKER" ]; then
    cp -a "$WATCHDOG_TEST_COMPLETE_ON_WAIT_SOURCE/." "$WATCHDOG_TEST_COMPLETE_ON_WAIT_TARGET/"
    touch "$WATCHDOG_TEST_COMPLETE_ON_WAIT_MARKER"
fi
if [ "${WATCHDOG_TEST_MARK_PEER_COMPLETE_ON_WAIT:-false}" = "true" ]; then
    touch "$WATCHDOG_TEST_PEER_TRAINING_COMPLETE"
fi
rm -f "$WATCHDOG_TEST_RUNNING_MARKER"
exit 0
""",
    )
    _write_executable(
        bin_dir / "rsync",
        """#!/bin/bash
printf 'rsync %s\n' "$*" >> "$WATCHDOG_TEST_OPERATION_LOG"
if [ -n "${WATCHDOG_TEST_RSYNC_FAIL_PATTERN:-}" ] && [[ "$*" == *"$WATCHDOG_TEST_RSYNC_FAIL_PATTERN"* ]]; then
    exit 12
fi
if [ -n "${WATCHDOG_TEST_RSYNC_DIFF_PATTERN:-}" ] && [[ "$*" == *"-rnic"* ]] && [[ "$*" == *"$WATCHDOG_TEST_RSYNC_DIFF_PATTERN"* ]]; then
    if [ "${WATCHDOG_TEST_RSYNC_DIFF_ONCE:-false}" != "true" ] || [ ! -f "$WATCHDOG_TEST_RSYNC_DIFF_MARKER" ]; then
        printf '%s\n' "${WATCHDOG_TEST_RSYNC_DIFF_OUTPUT:->fcst...... conflicting-state}"
        touch "$WATCHDOG_TEST_RSYNC_DIFF_MARKER"
        exit 0
    fi
fi
touch "$WATCHDOG_TEST_SYNC_MARKER"
destination="${!#}"
case "$destination" in
    *:*'/global_step'*/) touch "$WATCHDOG_TEST_PEER_DEEPSPEED_MARKER" ;;
esac
if [ -n "${WATCHDOG_TEST_DEEPSPEED_GATHER_SOURCE:-}" ]; then
    case "$destination" in
        *'/global_step'*/)
            case "$destination" in
                *:*) ;;
                *) cp "$WATCHDOG_TEST_DEEPSPEED_GATHER_SOURCE" "$destination/" ;;
            esac
            ;;
    esac
fi
if [ -n "${WATCHDOG_TEST_FSDP_GATHER_ROOT:-}" ]; then
    case "$destination" in
        *:*) ;;
        *'/pytorch_model_fsdp_0/'|*'/optimizer_0/')
            subdir="${destination%/}"
            subdir="${subdir##*/}"
            cp -a "$WATCHDOG_TEST_FSDP_GATHER_ROOT/$subdir/." "$destination/"
            ;;
    esac
fi
exit 0
""",
    )
    _write_executable(
        bin_dir / "ssh",
        """#!/bin/bash
printf 'ssh %s\n' "$*" >> "$WATCHDOG_TEST_OPERATION_LOG"
all_args="$*"
peer=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        -o) shift 2 ;;
        *) peer="$1"; break ;;
    esac
done
peer="${peer:-peer-node}"
map_value() {
    local mapping="$1" key="$2" fallback="$3" item
    IFS=';' read -r -a items <<< "$mapping"
    for item in "${items[@]}"; do
        if [ "${item%%=*}" = "$key" ]; then
            printf '%s\n' "${item#*=}"
            return
        fi
    done
    printf '%s\n' "$fallback"
}
case "$all_args" in
    *"watchdog_training_process_probe"*)
        [ "$peer" != "${WATCHDOG_TEST_MISSING_TRAINING_PEER:-}" ] || exit 28
        exit 0
        ;;
    *"watchdog_checkpoint_proposal_publish"*)
        [ "$peer" != "${WATCHDOG_TEST_REJECT_PROPOSAL_PEER:-}" ] || exit 27
        generation="$(printf '%s\n' "$all_args" | sed -n 's/.* generation=\\([^;][^;]*\\);.*/\\1/p')"
        leader="$(printf '%s\n' "$all_args" | sed -n 's/.* leader=\\([^;][^;]*\\);.*/\\1/p')"
        ckpt="$(printf '%s\n' "$all_args" | sed -n 's/.* ckpt=\\(checkpoint-[0-9][0-9]*\\);.*/\\1/p')"
        step="$(printf '%s\n' "$all_args" | sed -n 's/.* step=\\([0-9][0-9]*\\);.*/\\1/p')"
        [ -n "$generation" ] && [ -n "$leader" ] && [ -n "$ckpt" ] && [ -n "$step" ] || exit 20
        mkdir -p "$WATCHDOG_TEST_PEER_PROPOSAL_DIR"
        printf '%s %s %s %s\n' "$generation" "$leader" "$step" "$ckpt" > "$WATCHDOG_TEST_PEER_PROPOSAL_DIR/$peer"
        exit 0
        ;;
    *"watchdog_checkpoint_proposal_readback"*)
        expected="$(printf '%s\n' "$all_args" | sed -n 's/.* expected=\\([^;][^;]*\\);.*/\\1/p')"
        expected="${expected//\\\\ / }"
        [ -f "$WATCHDOG_TEST_PEER_PROPOSAL_DIR/$peer" ] || exit 21
        [ "$(cat "$WATCHDOG_TEST_PEER_PROPOSAL_DIR/$peer")" = "$expected" ] || exit 22
        exit 0
        ;;
    *"watchdog_checkpoint_proposal_ack"*)
        step="$(printf '%s\n' "$all_args" | sed -n 's/.* step=\\([0-9][0-9]*\\);.*/\\1/p')"
        accepted_steps="$(map_value "${WATCHDOG_TEST_PEER_ACCEPTED_STEPS_MAP:-}" "$peer" "")"
        if [ -n "$accepted_steps" ]; then
            case ",${accepted_steps}," in *",${step},"*) ;; *) exit 13 ;; esac
        else
            max_step="$(map_value "${WATCHDOG_TEST_PEER_MAX_STEP_MAP:-}" "$peer" 999999999)"
            [ -n "$step" ] && [ "$step" -le "$max_step" ] || exit 13
        fi
        layout="$(map_value "${WATCHDOG_TEST_PEER_LAYOUT_MAP:-}" "$peer" "${WATCHDOG_TEST_PEER_CHECKPOINT_LAYOUT:-plain}")"
        case "$layout" in deepspeed|fsdp|plain) printf '%s\n' "$layout" ;; *) exit 14 ;; esac
        exit 0
        ;;
    *"watchdog_checkpoint_consensus_stop"*)
        exit 0
        ;;
    *"watchdog_checkpoint_commit_publish"*)
        [ "$peer" != "${WATCHDOG_TEST_REJECT_COMMIT_PEER:-}" ] || exit 15
        expected="$(printf '%s\n' "$all_args" | sed -n 's/.* expected=\\([^;][^;]*\\);.*/\\1/p')"
        expected="${expected//\\\\ / }"
        [ -n "$expected" ] || exit 16
        mkdir -p "$WATCHDOG_TEST_PEER_COMMIT_DIR"
        printf '%s\n' "$expected" > "$WATCHDOG_TEST_PEER_COMMIT_DIR/$peer"
        exit 0
        ;;
    *"watchdog_checkpoint_commit_readback"*)
        [ "$peer" != "${WATCHDOG_TEST_MISMATCH_COMMIT_PEER:-}" ] || exit 17
        expected="$(printf '%s\n' "$all_args" | sed -n 's/.* expected=\\([^;][^;]*\\);.*/\\1/p')"
        expected="${expected//\\\\ / }"
        [ -f "$WATCHDOG_TEST_PEER_COMMIT_DIR/$peer" ] || exit 18
        [ "$(cat "$WATCHDOG_TEST_PEER_COMMIT_DIR/$peer")" = "$expected" ] || exit 19
        exit 0
        ;;
    *"watchdog_checkpoint_restart_publish"*)
        expected="$(printf '%s\n' "$all_args" | sed -n 's/.* expected=\\([^;][^;]*\\);.*/\\1/p')"
        expected="${expected//\\\\ / }"
        [ -f "$WATCHDOG_TEST_PEER_PROPOSAL_DIR/$peer" ] || exit 23
        [ -f "$WATCHDOG_TEST_PEER_COMMIT_DIR/$peer" ] || exit 24
        [ "$(cat "$WATCHDOG_TEST_PEER_PROPOSAL_DIR/$peer")" = "$expected" ] || exit 25
        [ "$(cat "$WATCHDOG_TEST_PEER_COMMIT_DIR/$peer")" = "$expected" ] || exit 26
        mkdir -p "$WATCHDOG_TEST_PEER_RESTART_DIR"
        printf '%s\n' "$expected" > "$WATCHDOG_TEST_PEER_RESTART_DIR/$peer"
        exit 0
        ;;
    *"training_lifecycle layout"*)
        if [ -f "$WATCHDOG_TEST_PEER_DEEPSPEED_MARKER" ]; then
            printf '%s\n' deepspeed
            exit 0
        fi
        layout="$(map_value "${WATCHDOG_TEST_PEER_LAYOUT_MAP:-}" "$peer" "${WATCHDOG_TEST_PEER_CHECKPOINT_LAYOUT:-plain}")"
        case "$layout" in
            deepspeed|fsdp|plain)
                printf '%s\n' "$layout"
                exit 0
                ;;
            *) exit 11 ;;
        esac
        ;;
    *"training_lifecycle checkpoint"*)
        [ -f "$WATCHDOG_TEST_SYNC_MARKER" ] || exit 9
        ;;
    *"training_lifecycle node-local-save"*)
        exit 0
        ;;
    *"training_lifecycle sync-candidate"*)
        exit 0
        ;;
    *"training_lifecycle consistency-marker"*)
        exit 0
        ;;
    *"training_lifecycle training-complete"*)
        [ -f "$WATCHDOG_TEST_PEER_TRAINING_COMPLETE" ] || exit 10
        ;;
esac
exit 0
        """,
    )
    _write_executable(
        bin_dir / "checkpoint-validator",
        """#!/bin/bash
if [ "${3:-}" = layout ]; then
    exec "$WATCHDOG_TEST_PYTHON" "$@"
fi
printf 'checkpoint-validator %s\n' "$*" >> "$WATCHDOG_TEST_OPERATION_LOG"
exit 0
""",
    )
    return bin_dir, tmux_log


def _write_consistency_marker(
    checkpoint: Path,
    *,
    step: int,
    world_size: int,
) -> None:
    (checkpoint / ".ddp_consistent").write_text(
        json.dumps(
            {
                "schema": "checkpoint_consistency",
                "version": 1,
                "global_step": step,
                "world_size": world_size,
            }
        )
        + "\n",
        encoding="utf-8",
    )


def _complete_checkpoint(output_dir: Path, step: int, *, world_size: int = 1) -> None:
    checkpoint = output_dir / f"checkpoint-{step}"
    checkpoint.mkdir(parents=True)
    _write_policy_files(checkpoint, step)
    if world_size > 1:
        (checkpoint / "rng_state.pth").unlink()
        for rank in range(world_size):
            _write_torch_state_zip(checkpoint / f"rng_state_{rank}.pth", payload=pickle.dumps({"cpu": b"state"}))
    _write_consistency_marker(checkpoint, step=step, world_size=world_size)


def _write_policy_files(path: Path, step: int) -> None:
    (path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "tiny",
            }
        ),
        encoding="utf-8",
    )
    (path / "vla_metadata.json").write_text("{}\n", encoding="utf-8")
    (path / "checkpoint_manifest.json").write_text(
        json.dumps(
            {
                "schema": "checkpoint_manifest",
                "version": 1,
                "model_family": "tiny",
                "metadata_file": "vla_metadata.json",
                "runtime": {
                    "action_horizon": 16,
                    "artifact_stage": "training",
                    "num_inference_steps": 4,
                    "training_compute_precision": "fp32", "training_model_state_required": False, "training_parameter_precision": "fp32", "reduction_precision": "fp32",
                    "parameter_precision": "fp32",
                    "optimizer_precision": "fp32",
                    "parameter_precision_overrides": {},
                },
                "global_step": step,
            }
        ),
        encoding="utf-8",
    )
    (path / "trainer_state.json").write_text(
        json.dumps({"global_step": step}),
        encoding="utf-8",
    )
    header = json.dumps(
        {"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
        separators=(",", ":"),
    ).encode("utf-8")
    header += b" " * (-len(header) % 8)
    (path / "model.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header + b"\x00" * 4
    )
    if path.name.startswith("checkpoint-"):
        _write_torch_state_zip(
            path / "optimizer.pt",
            payload=pickle.dumps({"state": {}, "param_groups": []}, protocol=4),
        )
        _write_torch_state_zip(
            path / "scheduler.pt",
            payload=pickle.dumps({"last_epoch": step}, protocol=4),
        )
        _write_torch_state_zip(
            path / "rng_state.pth",
            payload=pickle.dumps({"cpu": b"state"}, protocol=4),
        )


def _write_deepspeed_checkpoint(
    checkpoint: Path,
    *,
    step: int,
    dp_world_size: int = 1,
) -> Path:
    (checkpoint / "optimizer.pt").unlink(missing_ok=True)
    tag = checkpoint / f"global_step{step}"
    tag.mkdir()
    (checkpoint / "latest").write_text(f"global_step{step}\n", encoding="utf-8")
    _write_torch_state_zip(
        tag / "mp_rank_00_model_states.pt",
        payload=pickle.dumps(
            {
                "global_steps": step,
                "dp_world_size": dp_world_size,
                "mp_world_size": 1,
                "lr_scheduler": {"last_epoch": step},
            },
            protocol=4,
        ),
    )
    for rank in range(dp_world_size):
        _write_torch_state_zip(
            tag / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt",
            payload=pickle.dumps({"optimizer_state_dict": {}}, protocol=4),
        )
    return tag


def _write_partial_fsdp_checkpoint(checkpoint: Path) -> Path:
    (checkpoint / "model.safetensors").unlink()
    (checkpoint / "optimizer.pt").unlink()
    gather_root = checkpoint.parent.parent / "fsdp-peer-shards"
    for subdir in ("pytorch_model_fsdp_0", "optimizer_0"):
        local_dir = checkpoint / subdir
        local_dir.mkdir()
        (local_dir / ".metadata").write_bytes(
            pickle.dumps(
                {
                    "storage_data": [
                        {"relative_path": "rank0.distcp"},
                        {"relative_path": "rank1.distcp"},
                    ]
                },
                protocol=4,
            )
        )
        _write_torch_state_zip(local_dir / "rank0.distcp")
        peer_dir = gather_root / subdir
        peer_dir.mkdir(parents=True)
        _write_torch_state_zip(peer_dir / "rank1.distcp")
    return gather_root


def _mark_training_complete(output_dir: Path, step: int) -> None:
    _write_policy_files(output_dir, step)
    (output_dir / "training_complete.json").write_text(
        json.dumps(
            {
                "schema": "training_complete",
                "version": 1,
                "global_step": step,
            }
        ),
        encoding="utf-8",
    )


def _run_watchdog(
    tmp_path: Path,
    *,
    started: bool = False,
    checkpoint_observed: bool = False,
    max_restarts: int = 10,
    initial_resume: Path | None = None,
    scratch_restarts: str = "1",
    coordinate_restart: bool = False,
    node_rank: int = 0,
    peer_hosts: str = "peer-node",
    peer_output_dir: str | None = None,
    peer_checkpoint_layout: str = "plain",
    peer_layout_map: str = "",
    peer_max_step_map: str = "",
    peer_accepted_steps_map: str = "",
    bypass_checkpoint_validation: bool = False,
    peer_training_complete_on_wait: bool = False,
    deepspeed_gather_source: Path | None = None,
    fsdp_gather_root: Path | None = None,
    rsync_fail_pattern: str = "",
    rsync_diff_pattern: str = "",
    rsync_diff_output: str = "",
    rsync_diff_once: bool = False,
    reject_proposal_peer: str = "",
    reject_commit_peer: str = "",
    mismatch_commit_peer: str = "",
    missing_training_peer: str = "",
    peer_missing_threshold: int = 2,
    complete_on_wait_source: Path | None = None,
    complete_on_wait_target: Path | None = None,
    tmux_launch: str = "record",
) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    output_dir = tmp_path / "output"
    output_dir.mkdir(exist_ok=True)
    if started:
        (output_dir / ".watchdog_training_started").touch()
    if checkpoint_observed:
        (output_dir / ".watchdog_checkpoint_observed").touch()

    bin_dir, tmux_log = _fake_commands(tmp_path)
    train_script = tmp_path / "train.sh"
    _write_executable(
        train_script,
        '#!/bin/bash\nprintf "%s\\0" "${WANDB_API_KEY:-}" >> "$OUTPUT_DIR/received-keys"\n',
    )
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "OUTPUT_DIR": str(output_dir),
        "TMUX_SESSION": "enactive_watchdog_test",
        "INIT_CHECKPOINT": str(tmp_path / "initial-policy"),
        "TMUX_TARGET": "enactive_watchdog_test:0",
        "TRAIN_SCRIPT": str(train_script),
        "MODEL_CONFIG_FILE": str(tmp_path / "model.yaml"),
        "TRAIN_RUNTIME_CONFIG_FILE": str(tmp_path / "runtime.yaml"),
        "DATASET_CONFIG_FILE": str(tmp_path / "data.yaml"),
        "CHECK_INTERVAL": "0",
        "STARTUP_WAIT": "0",
        "WATCHDOG_RESTART_BACKOFF_SECONDS": "0",
        "WATCHDOG_RESTART_BACKOFF_MAX_SECONDS": "0",
        "WATCHDOG_MAX_SCRATCH_RESTARTS": scratch_restarts,
        "WATCHDOG_MAX_RESTARTS_IN_WINDOW": str(max_restarts),
        "WATCHDOG_TEST_TMUX_LOG": str(tmux_log),
        "WATCHDOG_TEST_TMUX_LAUNCH": tmux_launch,
        "WATCHDOG_TEST_PYTHON": sys.executable,
        "WATCHDOG_PYTHON_BIN": sys.executable,
        "WATCHDOG_TEST_OPERATION_LOG": str(tmp_path / "watchdog-operations.log"),
        "WATCHDOG_TEST_SYNC_MARKER": str(tmp_path / "watchdog-sync-complete"),
        "WATCHDOG_TEST_RUNNING_MARKER": str(tmp_path / "watchdog-running"),
        "WATCHDOG_TEST_PEER_TRAINING_COMPLETE": str(
            tmp_path / "peer-training-complete"
        ),
        "WATCHDOG_TEST_PEER_CHECKPOINT_LAYOUT": peer_checkpoint_layout,
        "WATCHDOG_TEST_PEER_LAYOUT_MAP": peer_layout_map,
        "WATCHDOG_TEST_PEER_MAX_STEP_MAP": peer_max_step_map,
        "WATCHDOG_TEST_PEER_ACCEPTED_STEPS_MAP": peer_accepted_steps_map,
        "WATCHDOG_TEST_PEER_DEEPSPEED_MARKER": str(
            tmp_path / "peer-deepspeed-synchronized"
        ),
        "WATCHDOG_TEST_MARK_PEER_COMPLETE_ON_WAIT": (
            "true" if peer_training_complete_on_wait else "false"
        ),
        "WATCHDOG_TEST_DEEPSPEED_GATHER_SOURCE": str(
            deepspeed_gather_source or ""
        ),
        "WATCHDOG_TEST_FSDP_GATHER_ROOT": str(fsdp_gather_root or ""),
        "WATCHDOG_TEST_RSYNC_FAIL_PATTERN": rsync_fail_pattern,
        "WATCHDOG_TEST_RSYNC_DIFF_PATTERN": rsync_diff_pattern,
        "WATCHDOG_TEST_RSYNC_DIFF_OUTPUT": rsync_diff_output,
        "WATCHDOG_TEST_RSYNC_DIFF_ONCE": "true" if rsync_diff_once else "false",
        "WATCHDOG_TEST_RSYNC_DIFF_MARKER": str(tmp_path / "rsync-diff-seen"),
        "WATCHDOG_TEST_REJECT_PROPOSAL_PEER": reject_proposal_peer,
        "WATCHDOG_TEST_REJECT_COMMIT_PEER": reject_commit_peer,
        "WATCHDOG_TEST_MISMATCH_COMMIT_PEER": mismatch_commit_peer,
        "WATCHDOG_TEST_MISSING_TRAINING_PEER": missing_training_peer,
        "WATCHDOG_PEER_MISSING_THRESHOLD": str(peer_missing_threshold),
        "WATCHDOG_TEST_PEER_COMMIT_DIR": str(tmp_path / "peer-commits"),
        "WATCHDOG_TEST_PEER_PROPOSAL_DIR": str(tmp_path / "peer-proposals"),
        "WATCHDOG_TEST_PEER_RESTART_DIR": str(tmp_path / "peer-restarts"),
        "WATCHDOG_TEST_COMPLETE_ON_WAIT_SOURCE": str(complete_on_wait_source or ""),
        "WATCHDOG_TEST_COMPLETE_ON_WAIT_TARGET": str(complete_on_wait_target or ""),
        "WATCHDOG_TEST_COMPLETE_ON_WAIT_MARKER": str(
            tmp_path / "complete-on-wait-applied"
        ),
        "ENACTIVE_NORM_STATS_CACHE_DIR": str(tmp_path / "enactive-norm-stats-cache"),
        "TMPDIR": str(tmp_path),
        "WANDB_API_KEY": "watchdog-test-key ' \n$HOME",
    }
    if coordinate_restart:
        topology_size = 1 + len(
            [peer for peer in peer_hosts.split(",") if peer.strip()]
        )
        env["WATCHDOG_COORDINATE_RESTART"] = "true"
        env["WATCHDOG_PEER_HOSTS"] = peer_hosts
        env["WATCHDOG_NODE_RANK"] = str(node_rank)
        env["WATCHDOG_LEADER_ID"] = f"test-node-{node_rank}:{node_rank}"
        env["NUM_NODES"] = str(topology_size)
        env["NUM_GPUS_PER_NODE"] = "1"
        env["WATCHDOG_PEER_PROJECT_ROOT"] = str(PROJECT_ROOT)
        env["WATCHDOG_PEER_OUTPUT_DIR"] = peer_output_dir or str(output_dir)
    if bypass_checkpoint_validation:
        env["WATCHDOG_PYTHON_BIN"] = str(bin_dir / "checkpoint-validator")
    if initial_resume is not None:
        env["WATCHDOG_INITIAL_RESUME_CHECKPOINT"] = str(initial_resume)
    # Coordinated recovery performs several strict lifecycle validations and
    # rsync inventory passes. Keep the test bounded, but allow normal cold
    # interpreter startup and the full two-phase recovery protocol to finish.
    watchdog_timeout = float(os.environ.get("WATCHDOG_TEST_TIMEOUT_SECONDS", "30"))
    result = subprocess.run(
        ["bash", str(WATCHDOG)],
        cwd=PROJECT_ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=watchdog_timeout,
        check=False,
    )
    return result, output_dir, tmux_log


def _launch_commands(tmux_log: Path) -> list[str]:
    if not tmux_log.exists():
        return []
    return [
        line
        for line in tmux_log.read_text(encoding="utf-8").splitlines()
        if line.startswith("send-keys ") and line.endswith(" Enter")
    ]


def _operations(tmp_path: Path) -> list[str]:
    path = tmp_path / "watchdog-operations.log"
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8").splitlines()


def test_watchdog_allows_one_scratch_retry_then_opens_circuit(tmp_path: Path) -> None:
    result, output_dir, tmux_log = _run_watchdog(tmp_path, tmux_launch="execute")

    assert result.returncode == 4
    assert len(_launch_commands(tmux_log)) == 2
    assert all(
        "INIT_CHECKPOINT=" + str(tmp_path / "initial-policy") in command
        and "ENACTIVE_NORM_STATS_CACHE_DIR=" in command
        for command in _launch_commands(tmux_log)
    )
    assert "watchdog-test-key" not in tmux_log.read_text(encoding="utf-8")
    assert (output_dir / "received-keys").read_bytes().split(b"\0") == [
        b"watchdog-test-key ' \n$HOME",
        b"watchdog-test-key ' \n$HOME",
        b"",
    ]
    assert not list(tmp_path.glob("enactive-watchdog-key.*"))
    assert "automatic scratch retry 1/1" in result.stdout
    assert "circuit breaker opens" in result.stdout
    assert (output_dir / ".watchdog_scratch_restart_count").read_text().strip() == "1"


def test_watchdog_rejected_tmux_dispatch_does_not_mark_launch(tmp_path: Path) -> None:
    result, output_dir, tmux_log = _run_watchdog(tmp_path, tmux_launch="reject")

    assert result.returncode == 1
    assert len(_launch_commands(tmux_log)) == 1
    assert "Failed to send the training command" in result.stdout
    assert not (output_dir / ".watchdog_training_started").exists()
    assert not list(tmp_path.glob("enactive-watchdog-key.*"))


def test_watchdog_only_resumes_latest_complete_checkpoint(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 100)
    _complete_checkpoint(output_dir, 200)

    result, _, tmux_log = _run_watchdog(tmp_path, started=True, max_restarts=2)

    launches = _launch_commands(tmux_log)
    assert result.returncode == 3
    assert len(launches) == 2
    assert all("checkpoint-200" in command for command in launches)
    assert all("checkpoint-100" not in command for command in launches)


def test_watchdog_never_falls_back_to_scratch_after_checkpoint_seen(tmp_path: Path) -> None:
    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        checkpoint_observed=True,
    )

    assert result.returncode == 4
    assert _launch_commands(tmux_log) == []
    assert "refusing to restart from scratch" in result.stdout


def test_watchdog_stale_initial_resume_cannot_override_latest_checkpoint(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 100)
    _complete_checkpoint(output_dir, 200)

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        max_restarts=1,
        initial_resume=output_dir / "checkpoint-100",
    )

    launches = _launch_commands(tmux_log)
    assert result.returncode == 3
    assert len(launches) == 1
    assert "checkpoint-200" in launches[0]
    assert "checkpoint-100" not in launches[0]
    assert "supersedes requested initial resume" in result.stdout


def test_watchdog_corrupt_scratch_count_fails_closed(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / ".watchdog_training_started").touch()
    (output_dir / ".watchdog_scratch_restart_count").write_text("corrupt\n", encoding="utf-8")

    result, _, tmux_log = _run_watchdog(tmp_path)

    assert result.returncode == 4
    assert _launch_commands(tmux_log) == []
    assert "failing closed" in result.stdout


def test_watchdog_rejects_scratch_retry_limit_above_one(tmp_path: Path) -> None:
    result, _, tmux_log = _run_watchdog(tmp_path, scratch_restarts="2")

    assert result.returncode == 1
    assert _launch_commands(tmux_log) == []
    assert "must be 0 or 1" in result.stdout


def test_watchdog_rejects_half_written_checkpoint_instead_of_starting_over(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output"
    checkpoint = output_dir / "checkpoint-30"
    checkpoint.mkdir(parents=True)
    (checkpoint / "trainer_state.json").write_text(
        json.dumps({"global_step": 30}),
        encoding="utf-8",
    )

    result, _, tmux_log = _run_watchdog(tmp_path, started=True)

    assert result.returncode == 4
    assert _launch_commands(tmux_log) == []
    assert "none passes the policy manifest/state contract" in result.stdout


def test_watchdog_rejects_invalid_explicit_resume_even_when_older_is_valid(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 20)
    incomplete = output_dir / "checkpoint-30"
    incomplete.mkdir()
    (incomplete / "trainer_state.json").write_text(
        json.dumps({"global_step": 30}),
        encoding="utf-8",
    )

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        initial_resume=incomplete,
    )

    assert result.returncode == 1
    assert _launch_commands(tmux_log) == []
    assert "not a complete policy checkpoint" in result.stdout


def test_watchdog_does_not_treat_root_config_as_training_completion(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / "config.json").write_text("{}\n", encoding="utf-8")

    result, _, tmux_log = _run_watchdog(tmp_path, started=True)

    assert result.returncode == 4
    assert len(_launch_commands(tmux_log)) == 1
    assert "Validated training_complete.json" not in result.stdout


def test_watchdog_exits_only_for_validated_training_completion(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _mark_training_complete(output_dir, 40)

    result, _, tmux_log = _run_watchdog(tmp_path)

    assert result.returncode == 0
    assert _launch_commands(tmux_log) == []
    assert "Validated training_complete.json" in result.stdout


def test_watchdog_fails_closed_on_invalid_training_completion_record(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _mark_training_complete(output_dir, 40)
    (output_dir / "training_complete.json").write_text(
        json.dumps(
            {
                "schema": "training_complete",
                "version": 1,
                "global_step": 41,
            }
        ),
        encoding="utf-8",
    )

    result, _, tmux_log = _run_watchdog(tmp_path)

    assert result.returncode == 6
    assert _launch_commands(tmux_log) == []
    assert "failed policy/state validation" in result.stdout


def test_multinode_checkpoint_is_synchronized_before_peer_strict_validation(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 50, world_size=2)
    (output_dir / "checkpoint-50" / "model.safetensors").unlink()
    (output_dir / "checkpoint-50" / "optimizer.pt").unlink()
    shard_dir = output_dir / "checkpoint-50" / "pytorch_model_fsdp_0"
    shard_dir.mkdir()
    (shard_dir / ".metadata").write_bytes(
        pickle.dumps(
            {"storage_data": [{"relative_path": "rank0.distcp"}]},
            protocol=4,
        )
    )
    _write_torch_state_zip(shard_dir / "rank0.distcp")
    optimizer_dir = output_dir / "checkpoint-50" / "optimizer_0"
    optimizer_dir.mkdir()
    (optimizer_dir / ".metadata").write_bytes(
        pickle.dumps(
            {"storage_data": [{"relative_path": "rank0.distcp"}]},
            protocol=4,
        )
    )
    _write_torch_state_zip(optimizer_dir / "rank0.distcp")

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        max_restarts=1,
        coordinate_restart=True,
        peer_checkpoint_layout="fsdp",
    )

    operations = (tmp_path / "watchdog-operations.log").read_text(
        encoding="utf-8"
    ).splitlines()
    first_sync = next(index for index, row in enumerate(operations) if row.startswith("rsync "))
    first_peer_validation = next(
        index
        for index, row in enumerate(operations)
        if index > first_sync
        if "training_lifecycle checkpoint" in row
    )
    assert result.returncode == 3
    assert first_sync < first_peer_validation
    assert "pytorch_model_fsdp_0" not in operations[first_sync]
    assert any("checkpoint-50" in command for command in _launch_commands(tmux_log))


def test_multinode_partial_deepspeed_is_rejected_before_any_sync(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 70, world_size=2)
    tag = _write_deepspeed_checkpoint(output_dir / "checkpoint-70", step=70)
    (tag / "bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt").unlink()

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        coordinate_restart=True,
        peer_checkpoint_layout="deepspeed",
        peer_training_complete_on_wait=True,
    )

    operations = (tmp_path / "watchdog-operations.log").read_text(
        encoding="utf-8"
    ).splitlines()
    assert result.returncode == 0
    assert not any(row.startswith("rsync ") for row in operations)
    assert (output_dir / "checkpoint-70" / "latest").read_text().strip() == (
        "global_step70"
    )
    assert _launch_commands(tmux_log) == []


def test_multinode_node_local_deepspeed_resumes_without_tag_union(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 71, world_size=2)
    checkpoint = output_dir / "checkpoint-71"
    tag = _write_deepspeed_checkpoint(checkpoint, step=71, dp_world_size=2)
    (checkpoint / ".ddp_consistent").unlink()
    (tag / "bf16_zero_pp_rank_1_mp_rank_00_optim_states.pt").unlink()
    (checkpoint / "rng_state_1.pth").unlink()

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        max_restarts=1,
        coordinate_restart=True,
        peer_checkpoint_layout="deepspeed",
    )

    operations = _operations(tmp_path)
    assert result.returncode == 3
    assert not any("/checkpoint-71/global_step71/" in row for row in operations)
    assert any("checkpoint-71" in command for command in _launch_commands(tmux_log))


def test_coordinated_partial_fsdp_enters_sync_then_strictly_validates(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 74, world_size=2)
    checkpoint = output_dir / "checkpoint-74"
    gather_root = _write_partial_fsdp_checkpoint(checkpoint)

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        max_restarts=1,
        coordinate_restart=True,
        peer_checkpoint_layout="fsdp",
        fsdp_gather_root=gather_root,
    )

    operations = (tmp_path / "watchdog-operations.log").read_text(
        encoding="utf-8"
    ).splitlines()
    first_gather = next(
        index
        for index, row in enumerate(operations)
        if row.startswith("rsync ")
        and "--ignore-existing peer-node:" in row
        and "/checkpoint-74/pytorch_model_fsdp_0/" in row
    )
    first_peer_strict_validation = next(
        index
        for index, row in enumerate(operations)
        if index > first_gather
        if "training_lifecycle checkpoint" in row
    )

    assert result.returncode == 3
    assert (checkpoint / "pytorch_model_fsdp_0/rank1.distcp").is_file()
    assert (checkpoint / "optimizer_0/rank1.distcp").is_file()
    assert first_gather < first_peer_strict_validation
    assert any("checkpoint-74" in command for command in _launch_commands(tmux_log))


def test_coordinated_restart_resolves_relative_peer_output_from_project_root(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 75, world_size=2)

    result, _, _ = _run_watchdog(
        tmp_path,
        started=True,
        max_restarts=1,
        coordinate_restart=True,
        peer_output_dir="output/peer-run",
    )

    proposal_ack = next(
        row
        for row in _operations(tmp_path)
        if "watchdog_checkpoint_proposal_ack" in row
    )
    assert result.returncode == 3
    assert f"{PROJECT_ROOT}/output/peer-run/checkpoint-75" in proposal_ack


def test_deepspeed_sync_rejects_foreign_step_before_any_rsync(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 71, world_size=2)
    foreign_tag = output_dir / "checkpoint-71" / "global_step70"
    foreign_tag.mkdir()
    _write_torch_state_zip(foreign_tag / "mp_rank_00_model_states.pt")

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        coordinate_restart=True,
        bypass_checkpoint_validation=True,
        peer_training_complete_on_wait=True,
    )

    operations = (tmp_path / "watchdog-operations.log").read_text(
        encoding="utf-8"
    ).splitlines()
    assert result.returncode == 0
    assert not any(row.startswith("rsync ") for row in operations)
    assert _launch_commands(tmux_log) == []
    assert "No checkpoint step has proposal ACKs from every peer" in result.stdout


def test_deepspeed_sync_rejects_mixed_fsdp_layout_before_any_rsync(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 72, world_size=2)
    _write_deepspeed_checkpoint(output_dir / "checkpoint-72", step=72)
    (output_dir / "checkpoint-72" / "pytorch_model_fsdp_0").mkdir()

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        coordinate_restart=True,
        bypass_checkpoint_validation=True,
        peer_training_complete_on_wait=True,
    )

    operations = (tmp_path / "watchdog-operations.log").read_text(
        encoding="utf-8"
    ).splitlines()
    assert result.returncode == 0
    assert not any(row.startswith("rsync ") for row in operations)
    assert _launch_commands(tmux_log) == []


def test_deepspeed_sync_rejects_invalid_peer_layout_before_any_rsync(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 73, world_size=2)

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        coordinate_restart=True,
        peer_checkpoint_layout="foreign-step",
        peer_training_complete_on_wait=True,
    )

    operations = (tmp_path / "watchdog-operations.log").read_text(
        encoding="utf-8"
    ).splitlines()
    assert result.returncode == 0
    assert not any(row.startswith("rsync ") for row in operations)
    assert _launch_commands(tmux_log) == []


def test_coordinated_peer_waits_for_incomplete_checkpoint_to_be_synchronized(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output"
    incomplete = output_dir / "checkpoint-60"
    incomplete.mkdir(parents=True)
    (incomplete / "trainer_state.json").write_text(
        json.dumps({"global_step": 60}),
        encoding="utf-8",
    )
    sync_source_root = tmp_path / "sync-source"
    synced = sync_source_root / "checkpoint-60"
    sync_source_root.mkdir()
    _complete_checkpoint(sync_source_root, 60, world_size=2)

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        max_restarts=1,
        coordinate_restart=True,
        complete_on_wait_source=synced,
        complete_on_wait_target=incomplete,
    )

    assert result.returncode == 3
    assert "No checkpoint step has proposal ACKs from every peer" in result.stdout
    assert any("checkpoint-60" in command for command in _launch_commands(tmux_log))


def test_coordinated_peer_accepts_strict_remote_training_completion(
    tmp_path: Path,
) -> None:
    (tmp_path / "peer-training-complete").touch()

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        coordinate_restart=True,
    )

    assert result.returncode == 0
    assert _launch_commands(tmux_log) == []
    assert "cluster training is complete" in result.stdout


def test_running_training_takes_precedence_over_stale_peer_completion(
    tmp_path: Path,
) -> None:
    (tmp_path / "peer-training-complete").touch()
    (tmp_path / "watchdog-running").touch()

    result, output_dir, tmux_log = _run_watchdog(
        tmp_path,
        coordinate_restart=True,
    )

    running_log = result.stdout.index("Training process is running")
    completion_log = result.stdout.index("cluster training is complete")
    assert result.returncode == 0
    assert running_log < completion_log
    assert _launch_commands(tmux_log) == []

    probe = next(
        row for row in _operations(tmp_path) if "watchdog_training_process_probe" in row
    )
    assert f"{output_dir.name}" in probe
    assert str(output_dir) not in probe


def test_leader_recovers_when_local_ranks_hang_after_peer_process_exits(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 61, world_size=2)
    (tmp_path / "watchdog-running").touch()

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        max_restarts=1,
        coordinate_restart=True,
        missing_training_peer="peer-node",
        peer_missing_threshold=1,
    )

    operations = _operations(tmp_path)
    probe = next(
        index
        for index, row in enumerate(operations)
        if "watchdog_training_process_probe" in row
    )
    proposal = next(
        index
        for index, row in enumerate(operations)
        if "watchdog_checkpoint_proposal_ack" in row
    )
    assert result.returncode == 3
    assert probe < proposal
    assert "starting coordinated checkpoint recovery" in result.stdout
    assert any("checkpoint-61" in command for command in _launch_commands(tmux_log))


def test_running_training_uses_published_markers_without_strict_state_scan(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 10, world_size=2)
    (tmp_path / "peer-training-complete").touch()
    (tmp_path / "watchdog-running").touch()

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        coordinate_restart=True,
        bypass_checkpoint_validation=True,
    )

    operations = _operations(tmp_path)
    assert result.returncode == 0
    assert (output_dir / ".watchdog_checkpoint_observed").is_file()
    assert not any(row.startswith("checkpoint-validator ") for row in operations)
    assert _launch_commands(tmux_log) == []


def test_two_peers_select_highest_exact_common_step_before_any_stop(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 100, world_size=3)
    _complete_checkpoint(output_dir, 200, world_size=3)

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        max_restarts=1,
        coordinate_restart=True,
        peer_hosts="peer-a,peer-b",
        peer_layout_map="peer-a=plain;peer-b=plain",
        peer_accepted_steps_map="peer-a=200,100;peer-b=100",
    )

    operations = _operations(tmp_path)
    ack_200 = [
        index
        for index, row in enumerate(operations)
        if "watchdog_checkpoint_proposal_ack" in row and "step=200;" in row
    ]
    ack_100 = [
        index
        for index, row in enumerate(operations)
        if "watchdog_checkpoint_proposal_ack" in row and "step=100;" in row
    ]
    proposal_readbacks = [
        index
        for index, row in enumerate(operations)
        if "watchdog_checkpoint_proposal_readback" in row
    ]
    stops = [
        index
        for index, row in enumerate(operations)
        if "watchdog_checkpoint_consensus_stop" in row
    ]
    restart_markers = [
        index
        for index, row in enumerate(operations)
        if "watchdog_checkpoint_restart_publish" in row
    ]
    launches = _launch_commands(tmux_log)

    assert result.returncode == 3
    assert len(ack_200) >= 2
    assert len(ack_100) >= 2
    first_stop = min(stops)
    first_restart_marker = min(restart_markers)
    assert len([index for index in ack_200 if index < first_stop]) == 2
    assert len([index for index in ack_100 if index < first_stop]) == 2
    assert len([index for index in proposal_readbacks if index < first_stop]) == 2
    assert len([index for index in stops if index < first_restart_marker]) == 2
    assert first_stop < first_restart_marker
    assert len(launches) == 1
    assert "checkpoint-100" in launches[0]
    assert "checkpoint-200" not in launches[0]

    local_record = (output_dir / ".watchdog_resume_commit").read_text().strip()
    assert local_record.endswith(" 100 checkpoint-100")
    assert (output_dir / ".watchdog_resume_proposal").read_text().strip() == local_record
    for peer in ("peer-a", "peer-b"):
        assert (tmp_path / "peer-proposals" / peer).read_text().strip() == local_record
        assert (tmp_path / "peer-commits" / peer).read_text().strip() == local_record
        assert (tmp_path / "peer-restarts" / peer).read_text().strip() == local_record


def test_proposal_rejection_prevents_stop_sync_marker_and_launch(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 80, world_size=3)

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        coordinate_restart=True,
        peer_hosts="peer-a,peer-b",
        peer_layout_map="peer-a=plain;peer-b=plain",
        reject_proposal_peer="peer-b",
        peer_training_complete_on_wait=True,
    )

    operations = _operations(tmp_path)
    assert result.returncode == 0
    assert any("watchdog_checkpoint_proposal_publish" in row for row in operations)
    assert not any("watchdog_checkpoint_consensus_stop" in row for row in operations)
    assert not any(row.startswith("rsync ") for row in operations)
    assert not any("watchdog_checkpoint_commit_publish" in row for row in operations)
    assert not any("watchdog_checkpoint_restart_publish" in row for row in operations)
    assert _launch_commands(tmux_log) == []


def test_uncommitted_proposal_from_same_leader_is_resumed_after_restart(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 86, world_size=2)
    proposal = "generation-86 test-node-0:0 86 checkpoint-86"
    (output_dir / ".watchdog_resume_proposal").write_text(
        f"{proposal}\n",
        encoding="utf-8",
    )

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        max_restarts=1,
        coordinate_restart=True,
    )

    assert result.returncode == 3
    assert (output_dir / ".watchdog_resume_commit").read_text().strip() == proposal
    assert any("checkpoint-86" in command for command in _launch_commands(tmux_log))


def test_root_rsync_failure_prevents_commit_marker_and_launch(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 81, world_size=2)

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        coordinate_restart=True,
        rsync_fail_pattern="-rnic --delete --exclude=*/",
        peer_training_complete_on_wait=True,
    )

    operations = _operations(tmp_path)
    assert result.returncode == 0
    assert any(row.startswith("rsync ") for row in operations)
    assert not any("watchdog_checkpoint_commit_publish" in row for row in operations)
    assert not any("watchdog_checkpoint_restart_publish" in row for row in operations)
    assert _launch_commands(tmux_log) == []


def test_root_same_name_checksum_conflict_is_not_overwritten(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 82, world_size=2)

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        coordinate_restart=True,
        rsync_diff_pattern="--exclude=*/",
        peer_training_complete_on_wait=True,
    )

    operations = _operations(tmp_path)
    assert result.returncode == 0
    assert any("Checkpoint root inventory differs" in line for line in result.stdout.splitlines())
    assert not any("--include=rng_state_" in row for row in operations)
    assert not any("watchdog_checkpoint_commit_publish" in row for row in operations)
    assert not any("watchdog_checkpoint_restart_publish" in row for row in operations)
    assert _launch_commands(tmux_log) == []


def test_peer_missing_root_file_uses_rsync_receive_direction_and_is_filled(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 85, world_size=2)

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        coordinate_restart=True,
        rsync_diff_pattern="--exclude=*/",
        rsync_diff_output="<f+++++++++ rng_state_0.pth",
        peer_training_complete_on_wait=True,
    )

    operations = _operations(tmp_path)
    assert result.returncode == 0
    assert "Checkpoint root inventory differs" not in result.stdout
    assert any("--include=rng_state_" in row for row in operations)
    assert _launch_commands(tmux_log) == []


def test_node_local_trainer_history_is_normalized_after_resume_state_match(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 87, world_size=2)

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        max_restarts=1,
        coordinate_restart=True,
        rsync_diff_pattern="--exclude=*/",
        rsync_diff_output="<fcsT...... trainer_state.json",
        rsync_diff_once=True,
    )

    operations = _operations(tmp_path)
    assert result.returncode == 3
    assert any("trainer-state-fingerprint" in row for row in operations)
    assert any(row.startswith("rsync -ac --exclude=*/") for row in operations)
    assert any("checkpoint-87" in command for command in _launch_commands(tmux_log))


def test_peer_extra_root_file_is_rejected_before_root_gather(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 83, world_size=2)

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        coordinate_restart=True,
        rsync_diff_pattern="--exclude=*/",
        rsync_diff_output="*deleting   unexpected-root.bin",
        peer_training_complete_on_wait=True,
    )

    operations = _operations(tmp_path)
    assert result.returncode == 0
    assert "unexpected root artifact: unexpected-root.bin" in result.stdout
    assert not any("--include=rng_state_" in row for row in operations)
    assert not any("watchdog_checkpoint_commit_publish" in row for row in operations)
    assert not any("watchdog_checkpoint_restart_publish" in row for row in operations)
    assert _launch_commands(tmux_log) == []


def test_fsdp_checksum_conflict_prevents_commit_and_launch(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 84, world_size=2)
    checkpoint = output_dir / "checkpoint-84"
    gather_root = _write_partial_fsdp_checkpoint(checkpoint)

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        coordinate_restart=True,
        peer_checkpoint_layout="fsdp",
        fsdp_gather_root=gather_root,
        rsync_diff_pattern="pytorch_model_fsdp_0",
        peer_training_complete_on_wait=True,
    )

    operations = _operations(tmp_path)
    assert result.returncode == 0
    assert "pytorch_model_fsdp_0 differs" in result.stdout
    assert not any("watchdog_checkpoint_commit_publish" in row for row in operations)
    assert not any("watchdog_checkpoint_restart_publish" in row for row in operations)
    assert _launch_commands(tmux_log) == []


def test_stale_old_generation_marker_cannot_override_newer_commit(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 100, world_size=2)
    _complete_checkpoint(output_dir, 200, world_size=2)
    newer = "generation-new leader:0 200 checkpoint-200\n"
    stale = "generation-old leader:0 100 checkpoint-100\n"
    (output_dir / ".watchdog_resume_proposal").write_text(newer, encoding="utf-8")
    (output_dir / ".watchdog_resume_commit").write_text(newer, encoding="utf-8")
    (output_dir / ".watchdog_resume_checkpoint").write_text(stale, encoding="utf-8")

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        coordinate_restart=True,
        node_rank=1,
        peer_training_complete_on_wait=True,
    )

    assert result.returncode == 0
    assert "restart marker has no matching all-node commit" in result.stdout
    assert _launch_commands(tmux_log) == []
    assert (output_dir / ".watchdog_resume_checkpoint").read_text() == stale


def test_same_step_restart_reuses_committed_generation(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 90, world_size=2)
    record = "generation-reused test-node-0:0 90 checkpoint-90\n"
    (output_dir / ".watchdog_resume_proposal").write_text(record, encoding="utf-8")
    (output_dir / ".watchdog_resume_commit").write_text(record, encoding="utf-8")
    (tmp_path / "peer-proposals").mkdir()
    (tmp_path / "peer-commits").mkdir()
    (tmp_path / "peer-proposals" / "peer-node").write_text(record, encoding="utf-8")
    (tmp_path / "peer-commits" / "peer-node").write_text(record, encoding="utf-8")

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        max_restarts=1,
        coordinate_restart=True,
    )

    assert result.returncode == 3
    assert len(_launch_commands(tmux_log)) == 1
    assert "checkpoint-90" in _launch_commands(tmux_log)[0]
    assert (output_dir / ".watchdog_resume_proposal").read_text() == record
    assert (output_dir / ".watchdog_resume_commit").read_text() == record
    assert (tmp_path / "peer-restarts" / "peer-node").read_text() == record


def test_nonleader_never_selects_checkpoint_without_leader_marker(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 91, world_size=2)

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        coordinate_restart=True,
        node_rank=1,
        peer_training_complete_on_wait=True,
    )

    operations = _operations(tmp_path)
    assert result.returncode == 0
    assert "Non-leader rank waits" in result.stdout
    assert not any("watchdog_checkpoint_proposal_ack" in row for row in operations)
    assert not any("watchdog_checkpoint_consensus_stop" in row for row in operations)
    assert _launch_commands(tmux_log) == []


def test_complete_deepspeed_keeps_node_local_tag_directories(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _complete_checkpoint(output_dir, 92, world_size=2)
    _write_deepspeed_checkpoint(output_dir / "checkpoint-92", step=92, dp_world_size=2)

    result, _, tmux_log = _run_watchdog(
        tmp_path,
        started=True,
        max_restarts=1,
        coordinate_restart=True,
        peer_checkpoint_layout="deepspeed",
    )

    deepspeed_tag_sync = [
        row
        for row in _operations(tmp_path)
        if row.startswith("rsync ") and "/checkpoint-92/global_step92/" in row
    ]
    assert result.returncode == 3
    assert deepspeed_tag_sync == []
    assert len(_launch_commands(tmux_log)) == 1
    assert "checkpoint-92" in _launch_commands(tmux_log)[0]
