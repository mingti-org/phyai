"""Run the approved fixed-H16 real-scene check, without loading model weights."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import requests

from enactive.evaluation.online import dynamic_evaluation, insight
from enactive.core.common.episode_scheduler_protocol import atomic_json


def verify(output, events, *, managed, snapshots):
    rows = [json.loads(line) for line in (output / "result.json").read_text().splitlines() if line.strip()]
    assert len(rows) == 1
    row = rows[0]
    messages = [json.loads(line) for line in events.read_text().splitlines() if line.strip()]
    acts = [event for event in messages if event["kind"] == "act"]
    ends = [event for event in messages if event["kind"] == "episode_end"]
    assert [event["step"] for event in acts] == [0, 1, 2]
    assert [event["request_sequence"] for event in acts] == [0, 1, 2]
    assert all(event["identity"] == row["identity"] for event in acts)
    assert all(view["shape"] == [480, 640, 3] for event in acts for view in event["views"].values())
    assert all(len({view["sha256"] for view in event["views"].values()}) == 4 for event in acts)
    assert len(ends) == 1 and len(ends[0]["client_trajectory_xyyaw_m"]) == 3
    assert row["client_trajectory_xyyaw_m"] == ends[0]["client_trajectory_xyyaw_m"]
    trace = json.loads(Path(row["native_paths"]["trace"]).read_text())
    actions = [step["action"] for step in trace["steps"] if step.get("action", {}).get("source_action")]
    assert len(actions) == 2
    assert not any(action["action_limited"] for action in actions)
    assert [action["source_action"]["planning_horizon"] for action in actions] == [8, 8]
    assert actions[1]["source_action"]["values"][0] < 0
    assert json.loads((output / "coverage.json").read_text())["completed"] == 1
    assert (output / "run-result.json").is_file()
    completion = list(output.glob("attempts/*/*/completion.json"))
    assert len(completion) == int(managed)
    frames = list(output.glob("attempts/*/*/native/*/frames/*.jpg"))
    if snapshots:
        assert frames, "native snapshots were requested but not written"
    else:
        assert not frames
    return {"mode": "managed" if managed else "standalone", "episode_id": row["episode_id"],
            "inference_steps": [event["step"] for event in acts], "executed_steps": len(actions),
            "trajectory_rows": len(row["client_trajectory_xyyaw_m"]), "native_status": row["native_result"]["status"],
            "native_metrics": row["native_result"]["metrics"], "snapshots": len(frames), "session_ack": True,
            "completion": bool(completion), "runtime_attestation": row["runtime_attestation"]}


def batch_child(settings_path):
    settings = json.loads(Path(settings_path).read_text())
    args = SimpleNamespace(**settings["args"])
    args.repo = Path(args.repo)
    args.insight_root = Path(args.insight_root)
    control = settings["control"]
    original = dynamic_evaluation.process_specs
    def specs(*values, **kwargs):
        result = original(*values, **kwargs)
        for spec in result:
            spec.environment["INSIGHT_PROBE_CONTROL"] = control
            if spec.kind == "server":
                spec.command = [sys.executable, str(args.repo / "tools/ci/fixtures/insight_protocol.py"),
                                "--port", str(spec.port), "--events", settings["events"]]
            else:
                spec.command = [str(args.insight_python), str(args.repo / "tools/ci/fixtures/insight_native.py"), "--real"]
        return result
    with patch.object(dynamic_evaluation, "process_specs", specs):
        insight.run_insight(args)


def batch_events(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def batch_probe(args, root):
    import shutil
    import signal
    from enactive.evaluation.online.insight_runner import build_catalog
    from enactive.runtime.simulator.insight import InsightConfig
    sys.path.insert(0, str(root / "benchmarks/Light-INSIGHT-Bench/src"))
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = output / "insight.yaml"
    shutil.copyfile(args.insight_config, config)
    catalog = build_catalog(InsightConfig.load(config), ids=tuple(args.episode_id.split(",")), target=0)
    groups = [[row for row in catalog["episodes"] if row["scheduling_stage"] == stage] for stage in (0, 1)]
    assert all(len(group) == 3 and len({row["scene_path"] for row in group}) == 1 for group in groups)
    atomic_json(output / "selected.json", catalog)
    checkpoint = output / "protocol-fixture"
    checkpoint.mkdir()
    prompt = output / "fixture_prompt.py"
    prompt.write_text("# Fixed H16 service fixture; no model or prompt inference.\n")
    gates = output / "gates"
    gates.mkdir()
    control = {"gate_dir": str(gates), "gate_timeout": 240,
               "start_gate_ids": [row["episode_id"] for row in groups[0][:2]],
               "lifecycle_events": str(output / "lifecycle-events.jsonl")}
    if args.cancel_resume:
        control["hold_episode_id"] = groups[0][1]["episode_id"]
    control_path = output / "control.json"
    atomic_json(control_path, control)
    events_path = output / "protocol-events.jsonl"
    run = output / "run"
    settings = {"control": str(control_path), "events": str(events_path), "args": {
        "repo": str(root), "checkpoint": str(checkpoint), "prompt": str(prompt), "output": str(run),
        "insight_python": sys.executable, "insight_root": str(root / "benchmarks/Light-INSIGHT-Bench"),
        "insight_config": str(config), "scene_datasets": "", "ids": args.episode_id, "target": 0,
        "gpus": [args.gpu], "workers_per_gpu": 2, "policy_servers_per_gpu": args.replicas,
        "policy_cpu_threads": 1, "policy_inference_concurrency": 2, "base_port": args.port,
        "save_snapshots": args.save_snapshots, "resume_from": [str(run)]}}
    settings_path = output / "batch-settings.json"
    atomic_json(settings_path, settings)
    active = None
    logs = []
    def launch(name):
        log = (output / f"{name}.log").open("w")
        logs.append(log)
        return subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--batch-settings", str(settings_path)],
                                cwd=root, stdout=log, stderr=subprocess.STDOUT)
    def wait_for(predicate, description, timeout=480):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            if active.poll() is not None:
                raise RuntimeError(f"coordinator exited before {description}; see {output}")
            time.sleep(.1)
        raise TimeoutError(f"probe timed out waiting for {description}; see {output}")
    before = {}
    try:
        active = launch("initial")
        wait_for(lambda: len({event["identity"]["env_id"] for event in batch_events(events_path)
                             if event["kind"] == "gate" and event["name"] == "start"}) == 2,
                 "two simultaneous episode requests")
        (gates / "start").touch()
        if args.cancel_resume:
            def ready_to_cancel():
                nonlocal before
                ledger = run / "scheduler_state.json"
                if not ledger.exists():
                    return False
                state = json.loads(ledger.read_text())
                before = {key: row["lease"]["result_path"] for key, row in state["episodes"].items()
                          if row["status"] == "completed"}
                held = any(event["kind"] == "gate" and event["name"] == "hold" for event in batch_events(events_path))
                return held and 0 < len(before) < 6
            wait_for(ready_to_cancel, "committed result with another episode held")
            active.send_signal(signal.SIGTERM)
            active.wait(timeout=120)
            state = json.loads((run / "scheduler_state.json").read_text())
            assert state["status"] == "cancelled"
            assert all(record.get("closed") for record in state["processes"].values())
            confirmed = {key: row["lease"]["result_path"] for key, row in state["episodes"].items()
                         if row["status"] == "completed"}
            assert before.items() <= confirmed.items()
            before = confirmed
            atomic_json(output / "cancelled-state.json", state)
            (gates / "hold").touch()
            active = launch("resume")
        wait_for(lambda: active.poll() is not None, "batch completion", timeout=900)
        assert active.returncode == 0, f"batch failed; see {output}"
    finally:
        if active is not None and active.poll() is None:
            active.terminate()
            active.wait(timeout=120)
        for log in logs:
            log.close()
    state = json.loads((run / "scheduler_state.json").read_text())
    assert state["status"] == "complete"
    assert json.loads((run / "coverage.json").read_text())["completed"] == 6
    rows = batch_events(run / "result.json")
    assert len(rows) == len({row["episode_id"] for row in rows}) == 6
    assert len(json.loads((run / "run-result.json").read_text())["episodes"]) == 6
    events = batch_events(events_path)
    for row in rows:
        acts = [event for event in events if event["kind"] == "act" and event["identity"] == row["identity"]]
        assert [event["step"] for event in acts] == [0, 1, 2]
        assert all(view["shape"] == [480, 640, 3] for event in acts for view in event["views"].values())
        assert Path(row["native_paths"]["trace"]).is_file()
        assert any(event["kind"] == "episode_end" and event["event_id"] == row["session_end_ack"]["event_id"] for event in events)
    for key, path in before.items():
        assert state["episodes"][key]["lease"]["result_path"] == path
        assert state["episodes"][key]["attempts"] == 1
    life = [event for event in batch_events(output / "lifecycle-events.jsonl") if event["kind"] == "lifecycle_end"]
    workers = {(event["worker"], event["generation"]) for event in life}
    reused = False
    for worker, generation in workers:
        group = [event for event in life if (event["worker"], event["generation"]) == (worker, generation)]
        loads = [event["asset"] for event in group if event["method"] == "open_scene"]
        assert len(loads) <= 1, "a worker generation loaded more than one scene asset"
        reused |= sum(event["method"] == "reset" for event in group) > len(loads)
    assert reused, "no same-process scene reuse observed"
    mesh_finished = max(row["completed_at"] for row in state["episodes"].values() if row["task"]["payload"]["scheduling_stage"] == 0)
    gs_started = min(row["started_at"] for row in state["episodes"].values() if row["task"]["payload"]["scheduling_stage"] == 1)
    assert gs_started >= mesh_finished
    frames = list(run.glob("attempts/*/*/native/*/frames/*.jpg"))
    assert bool(frames) == args.save_snapshots
    evidence = {"replicas": args.replicas, "workers": 2, "completed": 6, "cancel_resume": args.cancel_resume,
                "preserved_committed": len(before), "same_scene_reused": reused,
                "mesh_finished_at": mesh_finished, "gaussian_started_at": gs_started,
                "snapshots": len(frames), "worker_generations": sorted(workers),
                "episode_ids": [row["episode_id"] for row in rows]}
    atomic_json(output / "verification.json", evidence)
    print(json.dumps(evidence, ensure_ascii=False), flush=True)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--batch-settings":
        batch_child(sys.argv[2])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--insight-config", required=True)
    parser.add_argument("--episode-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--mode", choices=("standalone", "managed", "batch"), required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--save-snapshots", action="store_true")
    parser.add_argument("--replicas", type=int, choices=(1, 2), default=1)
    parser.add_argument("--cancel-resume", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if args.mode == "batch":
        batch_probe(args, root)
        return
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    events = output / "protocol-events.jsonl"
    service_command = [sys.executable, str(root / "tools/ci/fixtures/insight_protocol.py"),
                       "--port", str(args.port), "--events", str(events)]
    run = output / "run"
    if args.mode == "standalone":
        with (output / "policy.log").open("w") as log:
            server = subprocess.Popen(service_command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
            try:
                for _ in range(100):
                    try:
                        requests.get(f"http://127.0.0.1:{args.port}/", timeout=.2).raise_for_status()
                        break
                    except requests.RequestException:
                        if server.poll() is not None:
                            raise RuntimeError("fixed protocol server failed")
                        time.sleep(.1)
                else:
                    raise RuntimeError("fixed protocol server startup timed out")
                command = [sys.executable, "-m", "enactive.evaluation.online.insight_runner", "standalone",
                           "--server-url", f"http://127.0.0.1:{args.port}/act", "--insight-root",
                           str(root / "benchmarks/Light-INSIGHT-Bench"), "--insight-config", args.insight_config,
                           "--ids", args.episode_id, "--out", str(run), "--gpu", str(args.gpu)]
                if args.save_snapshots:
                    command.append("--save-snapshots")
                subprocess.run(command, cwd=root, check=True)
            finally:
                server.terminate()
                server.wait(timeout=10)
    else:
        checkpoint = output / "protocol-fixture"
        checkpoint.mkdir()
        prompt = output / "fixture_prompt.py"
        prompt.write_text("# Fixed H16 service fixture; no model or prompt inference.\n")
        pool_args = SimpleNamespace(repo=root, checkpoint=checkpoint, prompt=prompt, output=run,
                                    insight_python=Path(sys.executable), insight_root=root / "benchmarks/Light-INSIGHT-Bench",
                                    insight_config=args.insight_config, scene_datasets="habitat_gs", ids=args.episode_id,
                                    target=1, gpus=[args.gpu], workers_per_gpu=1, policy_servers_per_gpu=1,
                                    policy_cpu_threads=1, policy_inference_concurrency=1, base_port=args.port,
                                    save_snapshots=args.save_snapshots, resume_from=[])
        original = dynamic_evaluation.process_specs
        def specs(*values, **kwargs):
            result = original(*values, **kwargs)
            for spec in result:
                if spec.kind == "server":
                    spec.command = service_command
            return result
        with patch.object(dynamic_evaluation, "process_specs", specs):
            insight.run_insight(pool_args)
    evidence = verify(run, events, managed=args.mode == "managed", snapshots=args.save_snapshots)
    atomic_json(output / "verification.json", evidence)
    print(json.dumps(evidence, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
