"""Tests for multi-UE parallel SpaceSim batch runner and concurrent catalog locking."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import unittest

from evals.run_mission import _upsert_spacesim_catalog
from evals.run_spacesim_parallel import (
    EpisodeSpec,
    ParallelSpaceSimRunner,
    WorkerEndpoint,
    detect_oom,
    parse_manifest,
    parse_worker_endpoints,
)


class SpaceSimParallelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="spacemind-parallel-test-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))

    def test_concurrent_upsert_catalog_preserves_all_entries_and_respects_batch_managed(
        self,
    ) -> None:
        batch_dir = self.tmp / "Qwen3.8-Flash-Next-FP8" / "batch-parallel"
        batch_dir.mkdir(parents=True)
        status_path = batch_dir / "evaluation-status.json"
        status_path.write_text(
            json.dumps({"state": "running", "completed": 0, "total": 16}) + "\n",
            encoding="utf-8",
        )

        old_env = os.environ.get("SPACEMIND_BATCH_STATUS_MANAGED")
        os.environ["SPACEMIND_BATCH_STATUS_MANAGED"] = "1"
        try:

            def _write(i: int) -> None:
                res = batch_dir / f"mission-{i:02d}-ep-{i:02d}.json"
                rec = batch_dir / f"recording-{i:02d}-ep-{i:02d}"
                res.write_text("{}", encoding="utf-8")
                rec.mkdir(exist_ok=True)
                _upsert_spacesim_catalog(
                    str(res),
                    str(rec),
                    suite="spacesim_dual_floating",
                    source_episode_id=f"ep-{i:02d}",
                    language=f"Task {i}",
                    status="task_done",
                )

            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(_write, range(1, 17)))
        finally:
            if old_env is None:
                os.environ.pop("SPACEMIND_BATCH_STATUS_MANAGED", None)
            else:
                os.environ["SPACEMIND_BATCH_STATUS_MANAGED"] = old_env

        eval_doc = json.loads(
            (batch_dir / "evaluation.json").read_text(encoding="utf-8")
        )
        recordings = [e["recording"] for e in eval_doc["episodes"]]
        self.assertEqual(len(recordings), 16)
        self.assertEqual(recordings, sorted(recordings))
        # Batch-managed status must NOT be overwritten to "completed" by individual episodes.
        status_doc = json.loads(status_path.read_text(encoding="utf-8"))
        self.assertEqual(status_doc["state"], "running")

    def test_parallel_runner_executes_4_workers_exclusively_and_supports_skip_completed(
        self,
    ) -> None:
        manifest_path = self.tmp / "episodes.tsv"
        rows = [f"{i:02d}\tleft\t2500\t600\tep-{i:02d}" for i in range(1, 9)]
        manifest_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        manifest = parse_manifest(manifest_path)
        self.assertEqual(len(manifest), 8)

        workers = parse_worker_endpoints(
            [
                "http://127.0.0.1:38000|/tmp/c0.json,http://127.0.0.1:38100|/tmp/c1.json",
                "http://127.0.0.1:38200|/tmp/c2.json",
                "http://127.0.0.1:38300|/tmp/c3.json",
            ]
        )
        self.assertEqual(len(workers), 4)

        run_dir = self.tmp / "run-4ue"
        stub_script = self.tmp / "stub_mission.py"
        stub_script.write_text(
            "import json, os, pathlib, sys, time\n"
            "out_file, rec_dir, url, ep_id = sys.argv[1:5]\n"
            "assert os.environ.get('SPACEMIND_BATCH_STATUS_MANAGED') == '1'\n"
            "pathlib.Path(rec_dir).mkdir(parents=True, exist_ok=True)\n"
            "time.sleep(0.12)\n"
            "pathlib.Path(out_file).write_text(json.dumps({\n"
            "    'mission': {'status': 'task_done', 'total_cycles': 4, 'elapsed_s': 12.3, 'worker': url},\n"
            "    'evaluation': {'control_steps': 600},\n"
            "}))\n",
            encoding="utf-8",
        )

        def _build_cmd(
            spec: EpisodeSpec, worker: WorkerEndpoint, out_file: Path, rec_dir: Path
        ):
            return [
                sys.executable,
                str(stub_script),
                str(out_file),
                str(rec_dir),
                worker.url,
                spec.episode_id,
            ]

        runner = ParallelSpaceSimRunner(
            manifest=manifest,
            run_dir=run_dir,
            workers=workers,
            job_id="test-4ue",
            node="test-node",
            build_replay=False,
            oom_poll_s=0.1,
            command_builder=_build_cmd,
        )
        t0 = time.monotonic()
        rc = runner.run()
        dt = time.monotonic() - t0
        self.assertEqual(rc, 0)
        # 8 episodes * 0.12s across 4 workers -> ~0.25s (definitely < 0.8s serial 0.96s)
        self.assertLess(dt, 0.85)

        status_doc = json.loads(
            (run_dir / "evaluation-status.json").read_text(encoding="utf-8")
        )
        self.assertEqual(status_doc["state"], "completed")
        self.assertEqual(status_doc["completed"], 8)
        self.assertEqual(status_doc["failed"], 0)
        self.assertEqual(status_doc["workers"], 4)

        summary_lines = (
            (run_dir / "summary-test-4ue.tsv").read_text(encoding="utf-8").splitlines()
        )
        self.assertEqual(len(summary_lines), 9)  # header + 8 sorted episodes
        used_workers = {line.split("\t")[-1] for line in summary_lines[1:]}
        self.assertEqual(len(used_workers), 4)

        # Resume with skip_completed=True skips all 8 finished episodes without spawning stub
        called = []
        runner_resume = ParallelSpaceSimRunner(
            manifest=manifest,
            run_dir=run_dir,
            workers=workers,
            job_id="test-resume",
            node="test-node",
            build_replay=False,
            skip_completed=True,
            oom_poll_s=0.1,
            command_builder=lambda *a: called.append(a)
            or [sys.executable, "-c", "pass"],
        )
        self.assertEqual(runner_resume.run(), 0)
        self.assertEqual(called, [])

    def test_parallel_runner_pauses_immediately_on_sglang_oom(self) -> None:
        manifest = [
            EpisodeSpec(f"{i:02d}", "left", 2500, 600, f"ep-{i:02d}")
            for i in range(1, 9)
        ]
        workers = [
            WorkerEndpoint(i, f"http://127.0.0.1:{38000 + i * 100}", f"/tmp/c{i}.json")
            for i in range(4)
        ]
        run_dir = self.tmp / "run-oom"
        server_log = self.tmp / "server.log"
        server_log.write_text("SGLang server ready\n", encoding="utf-8")
        self.assertIsNone(detect_oom(server_log))

        # Trigger OOM 0.25s after launch while 4 slow workers are running
        def _inject_oom() -> None:
            time.sleep(0.25)
            with server_log.open("a", encoding="utf-8") as f:
                f.write(
                    "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB\n"
                )

        injector = threading.Thread(target=_inject_oom, daemon=True)
        injector.start()

        runner = ParallelSpaceSimRunner(
            manifest=manifest,
            run_dir=run_dir,
            workers=workers,
            job_id="test-oom",
            node="test-node",
            build_replay=False,
            server_log=server_log,
            oom_poll_s=0.1,
            command_builder=lambda *_: [
                sys.executable,
                "-c",
                "import time; time.sleep(10)",
            ],
        )
        t0 = time.monotonic()
        rc = runner.run()
        dt = time.monotonic() - t0
        injector.join(timeout=2.0)

        self.assertEqual(rc, 2)
        self.assertLess(dt, 3.0)
        status_doc = json.loads(
            (run_dir / "evaluation-status.json").read_text(encoding="utf-8")
        )
        self.assertEqual(status_doc["state"], "interrupted")
        self.assertIn("paused_oom", status_doc.get("error", ""))
        self.assertLess(status_doc["completed"], 8)

    def test_six_column_manifest_instruction_override_and_cross_side_reach_and_planner_prompt(
        self,
    ) -> None:
        from adapters.spacesim.config import SpaceSimConfig
        from src.contracts.profiles import load_control_profile, load_env_profile
        from src.prompts.composer import PromptComposer

        manifest_path = self.tmp / "episodes-cross.tsv"
        manifest_path.write_text(
            "01\tcross-left\t2500\t600\tep-right-obj\tWith the left hand, catch the black aviation plug.\n"
            "02\tauto-arm\t2500\t600\tep-free\tCatch the floating object and bring it back above the workbench.\n"
            "03\tleft\t2500\t600\tep-5col\n",
            encoding="utf-8",
        )
        items = parse_manifest(manifest_path)
        self.assertEqual(len(items), 3)
        self.assertEqual(
            items[0].instruction, "With the left hand, catch the black aviation plug."
        )
        self.assertEqual(
            items[1].instruction,
            "Catch the floating object and bring it back above the workbench.",
        )
        self.assertEqual(items[2].instruction, "")

        runner = ParallelSpaceSimRunner(
            manifest=items,
            run_dir=self.tmp / "run-cmd",
            workers=[WorkerEndpoint(0, "http://127.0.0.1:38000", "/tmp/c0.json")],
            job_id="cmd-check",
            node="test-node",
        )
        cmd0 = runner.build_command(
            items[0], runner.workers[0], self.tmp / "m0.json", self.tmp / "r0"
        )
        self.assertIn("--spacesim-instruction", cmd0)
        self.assertIn("With the left hand, catch the black aviation plug.", cmd0)
        cmd2 = runner.build_command(
            items[2], runner.workers[0], self.tmp / "m2.json", self.tmp / "r2"
        )
        self.assertNotIn("--spacesim-instruction", cmd2)

        self.assertGreaterEqual(SpaceSimConfig().reach_m, 1.32)
        from src.contracts.robot import ArmSpec, Capabilities
        from src.skills.registry import build_skill_registry

        env = load_env_profile("spacesim_dual_floating")
        caps = Capabilities(
            backend_name="spacesim_dual",
            frame_name="cubesat_bus",
            arms=(ArmSpec(arm_id="left", dof=6), ArmSpec(arm_id="right", dof=6)),
            active_arm="left",
        )
        skills = build_skill_registry(env.skills)
        bundle = PromptComposer().compose(env, caps, active_skills=skills.specs())
        planner_text = (
            str(bundle.planner.get("system") or "")
            + " "
            + str(bundle.planner.get("capabilities_block") or "")
        )
        self.assertIn("left", planner_text.lower())
        self.assertIn("right", planner_text.lower())

    def test_capture_service_manifest_builds_task_and_initial_state_flags(self) -> None:
        manifest_path = self.tmp / "scene2.tsv"
        init_json = '{"gap_m": 0.35, "bearing_x_deg": 3.0}'
        manifest_path.write_text(
            f"01\tdual\t7000\t600\tcapture_then_drawer_cycle\tOpen the drawer.\t{init_json}\n",
            encoding="utf-8",
        )
        items = parse_manifest(manifest_path)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].capture_initial_state, init_json)
        runner = ParallelSpaceSimRunner(
            manifest=items,
            run_dir=self.tmp / "run-s2",
            workers=[WorkerEndpoint(0, "http://127.0.0.1:39900", "/tmp/c.json")],
            job_id="s2-test",
            node="n0",
            env_name="spacesim_capture_service",
            continuous_video=False,
            build_replay=False,
        )
        cmd = runner.build_command(
            items[0], runner.workers[0], self.tmp / "m.json", self.tmp / "rec"
        )
        self.assertIn("--spacesim-task", cmd)
        self.assertIn("capture_then_drawer_cycle", cmd)
        self.assertNotIn("--spacesim-episode", cmd)
        self.assertIn("--spacesim-instruction", cmd)
        self.assertIn("--spacesim-capture-initial-state", cmd)
        self.assertIn(init_json, cmd)


if __name__ == "__main__":
    unittest.main()
