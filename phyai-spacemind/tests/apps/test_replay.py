"""Focused replay contracts; fixtures live only under project tmp/."""

import io
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import imageio.v2 as imageio
from fastapi.testclient import TestClient
from PIL import Image

from src.recording import MissionRecorder, with_source
from tools.build_replay import build
from web.replay import create_app, execution_segments


class ReplayTest(unittest.TestCase):
    def setUp(self):
        temporary_root = Path(__file__).resolve().parents[1] / "tmp"
        temporary_root.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(
            prefix="replay-test-", dir=temporary_root
        )
        self.root = Path(self.temp.name)
        self.recording = self.root / "experiment/recording-1"
        (self.recording / "images").mkdir(parents=True)
        Image.new("RGB", (32, 32), "red").save(self.recording / "images/a.jpg")
        calls = [
            {"n": 1, "t": 15, "latency_s": 2, "role": "planner", "images": ["a.jpg"]},
            {"n": 2, "t": 18, "latency_s": 1, "role": "memory", "images": []},
        ]
        (self.recording / "calls.jsonl").write_text("\n".join(map(json.dumps, calls)))
        (self.recording.parent / "mission-1").write_text(
            json.dumps(
                {
                    "language": "test task",
                    "task_success": {"passed": False},
                    "mission": {"status": "timeout"},
                }
            )
        )
        self.client = TestClient(create_app(self.root))
        self.run = "experiment/recording-1"

    def tearDown(self):
        self.client.close()
        self.temp.cleanup()

    def test_native_result_and_partial_append(self):
        with (self.recording / "calls.jsonl").open("a") as handle:
            handle.write('\n{"n":')
        runs = self.client.get("/api/runs").json()
        self.assertEqual(runs[0]["calls"], 2)
        self.assertIs(runs[0]["passed"], False)
        result = self.client.get("/api/run", params={"run": self.run}).json()
        self.assertEqual(result["task"], "test task")
        self.assertEqual(result["videos"], [])

    def test_media_range_and_path_boundaries(self):
        params = {"run": self.run, "path": "images/a.jpg"}
        response = self.client.get(
            "/api/media", params=params, headers={"Range": "bytes=0-9"}
        )
        self.assertEqual(response.status_code, 206)
        self.assertEqual(len(response.content), 10)
        for path in ["../../mission-1", "calls.jsonl", "images/missing.jpg"]:
            self.assertEqual(
                self.client.get(
                    "/api/media", params={**params, "path": path}
                ).status_code,
                404,
            )
        (self.recording / "images/escape.jpg").symlink_to(
            self.root / "experiment/mission-1"
        )
        self.assertEqual(
            self.client.get(
                "/api/media", params={**params, "path": "images/escape.jpg"}
            ).status_code,
            404,
        )
        self.assertEqual(
            self.client.get("/api/run", params={"run": "../"}).status_code, 404
        )

    def test_unavailable_control_readings_are_json_null(self):
        path = self.recording / "controls.jsonl"
        raw = json.dumps(
            {
                "tick": 1,
                "approach_control": {
                    "key_age_s": float("inf"),
                    "axis_age_s": float("nan"),
                    "tip_residual_mm": float("-inf"),
                    "descent_speed_mm_s": 0.0,
                },
            }
        )
        path.write_text(raw + "\n")
        response = self.client.get("/api/run", params={"run": self.run})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["controls"][0]["approach_control"],
            {
                "key_age_s": None,
                "axis_age_s": None,
                "tip_residual_mm": None,
                "descent_speed_mm_s": 0.0,
            },
        )
        self.assertEqual(path.read_text(), raw + "\n")

    def test_reconstructed_video_links_every_call(self):
        build(self.recording)
        result = self.client.get("/api/run", params={"run": self.run}).json()
        video = result["videos"][0]
        self.assertEqual(video["kind"], "inputs")
        self.assertEqual([x["call"] for x in video["index"]], [1, 2])
        self.assertEqual([x["time"] for x in video["index"]], [0, 1])
        reader = imageio.get_reader(self.recording / "replay/inputs.mp4")
        self.assertEqual(reader.count_frames(), 4)
        reader.close()

    def test_camera_video_retains_frame_alignment_on_resize(self):
        recorder = MissionRecorder(str(self.root / "camera"), fps=5)
        for size in [32, 48]:
            buffer = io.BytesIO()
            Image.new("RGB", (size, size), "blue").save(buffer, format="JPEG")
            recorder.on_frame("scene", buffer.getvalue(), size, size)
        result = recorder.finish()
        self.assertEqual(result["fps"], 5)
        self.assertEqual(result["frames"], 2)
        self.assertEqual(result["problems"], [])
        reader = imageio.get_reader(self.root / "camera/scene.mp4")
        self.assertEqual(reader.count_frames(), 2)
        reader.close()

    def test_variable_control_chunks_keep_simulation_speed_and_source_identity(self):
        from src.recording.recorder import simulation_frame_indices

        rec = MissionRecorder(str(self.recording))
        times = [138.02, 138.32, 138.34, 138.36, 138.66]
        sources = []
        for i, capture in enumerate(times):
            sources.append(
                rec.on_environment(
                    {
                        "scene": np.full((16, 16, 3), 20 + i * 40, dtype=np.uint8),
                        "wrist": np.full((16, 16, 3), 20 + i * 40, dtype=np.uint8),
                    },
                    capture,
                    100 + i,
                    50.0,
                )
            )
        self.assertEqual([x["frame"] for x in sources], list(range(5)))
        self.assertEqual(
            [x["video_time"] for x in sources], [0.0, 0.3, 0.32, 0.34, 0.64]
        )
        result = rec.finish()
        self.assertEqual(result["problems"], [])
        self.assertEqual(result["environment"]["frames"], 5)
        for name in result["environment"]["videos"]:
            reader = imageio.get_reader(self.recording / name)
            try:
                self.assertEqual(reader.count_frames(), 33)
                self.assertAlmostEqual(
                    reader.get_meta_data()["duration"], 0.66, places=2
                )
                for tick, brightness in [
                    (14, 20),
                    (15, 60),
                    (16, 100),
                    (17, 140),
                    (31, 140),
                    (32, 180),
                ]:
                    self.assertAlmostEqual(
                        float(reader.get_data(tick).mean()), brightness, delta=4
                    )
            finally:
                reader.close()
        detail = self.client.get("/api/run", params={"run": self.run}).json()
        self.assertEqual(
            [x["time"] for x in detail["videos"][0]["index"]],
            [0.0, 0.3, 0.32, 0.34, 0.64],
        )
        self.assertEqual(
            simulation_frame_indices([0.0, 0.3, 0.3, 0.32], 50), [0] * 15 + [2, 3]
        )
        for times in [[0.0, -0.1], [0.0, float("nan")], [0.0, 0.3, 0.2]]:
            with self.assertRaises(ValueError):
                simulation_frame_indices(times, 50)

    def test_accumulated_large_simulation_clock_keeps_libero_frame_alignment(self):
        from src.recording.recorder import simulation_frame_indices

        origin = clock = 1000000.0
        times = []
        for _ in range(1001):
            times.append(round(clock - origin, 9))
            clock += 0.05
        self.assertEqual(simulation_frame_indices(times, 20.0), list(range(1001)))
        self.assertEqual(simulation_frame_indices([0.0, 0.30001], 50.0), [0] * 16 + [1])

    def test_vlm_client_explicit_recorder_and_source_metadata(self):
        from src.vlm.client import QwenClient

        pixels = np.zeros((32, 32, 3), dtype=np.uint8)
        recorder = MissionRecorder(str(self.recording), video=False)
        src0 = recorder.on_environment({"scene": pixels}, 0.0, 0.0, 20.0)
        src1 = recorder.on_environment({"scene": pixels}, 0.15, 0.15, 20.0)
        before = with_source(pixels, dict(src0, camera="scene"))
        after = with_source(pixels, dict(src1, camera="scene"))
        response = SimpleNamespace(
            status_code=200,
            json=lambda: {"choices": [{"message": {"content": '{"done": false}'}}]},
        )
        client = QwenClient(post=lambda *args, **kwargs: response, recorder=recorder)
        (self.recording / "calls.jsonl").write_text("")
        reply = client.ask_json("compare before and after", images=[before, after])
        self.assertTrue(reply.ok)
        rows = [
            json.loads(ln)
            for ln in (self.recording / "calls.jsonl").read_text().splitlines()
            if ln.strip()
        ]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["images"][0], rows[0]["images"][1])
        recorder.finish()

    def test_execution_association_does_not_assign_rule_motion_to_model(self):
        answer = {"command": {"actions": [{"type": "move"}]}}
        calls = [{"n": 7, "t": 3, "role": "executor", "reply_json": answer}]
        events = [
            {
                "event": "proposed",
                "t": 4,
                "attempts": [{"data": answer}],
                "deltas": [{"label": "down"}],
            },
            {"event": "step_start", "t": 5, "label": "down [1/2]"},
            {"event": "step_end", "t": 6},
            {"event": "step_start", "t": 7, "label": "down", "source_call": None},
            {"event": "step_end", "t": 8},
            {"event": "step_start", "t": 9, "label": "open"},
        ]
        rows = execution_segments(events, calls)
        self.assertEqual(rows[0]["source_call"], 7)
        self.assertEqual(rows[0]["association"], "event_match")
        self.assertEqual(rows[0]["end"], 6)
        self.assertIsNone(rows[1]["source_call"])
        self.assertIsNone(rows[2]["source_call"])

    def test_live_wall_status_and_frame_endpoints(self):
        from fastapi.testclient import TestClient
        from web.replay import create_app

        eval_dir = self.root / "Qwen3.8-27B" / "20261126-live-test"
        eval_dir.mkdir(parents=True, exist_ok=True)
        (eval_dir / "evaluation.json").write_text(
            json.dumps(
                {
                    "name": "Live Wall Test",
                    "model": "Qwen3.8-27B (No-Thinking)",
                    "episodes": [
                        {
                            "recording": "recording-01-ep-live",
                            "result": "mission-01-ep-live.json",
                            "source_episode_id": "ep-live",
                            "language": "Catch the yellow box",
                            "suite": "spacesim_dual_floating",
                        }
                    ],
                }
            )
        )
        (eval_dir / "evaluation-status.json").write_text(
            json.dumps(
                {
                    "state": "running",
                    "active_episodes": ["w1:01:left:ep-live"],
                }
            )
        )
        rec_dir = eval_dir / "recording-01-ep-live"
        rec = MissionRecorder(
            str(rec_dir),
            video=False,
            live_frame_interval_s=0.0,
            live_status_interval_s=0.0,
        )
        rec.set_task("Catch the rotating locking rod")
        rec.on_environment(
            {
                "scene": np.full((600, 800, 3), 120, dtype=np.uint8),
                "left_wrist": np.full((480, 640, 3), 90, dtype=np.uint8),
                "right_wrist": np.full((480, 640, 3), 60, dtype=np.uint8),
            },
            0.1,
            0.1,
            10.0,
        )
        rec.on_event({"event": "subgoal_start", "name": "capture_box"})
        tok = rec.on_call_start("executor", detail="action", thinking=True)

        client = TestClient(create_app(self.root))
        res = client.get("/api/live-workers")
        self.assertEqual(res.status_code, 200)
        workers = res.json()["workers"]
        self.assertEqual(len(workers), 1)
        w = workers[0]
        self.assertEqual(w["worker"], "w1")
        self.assertEqual(w["idx_tag"], "#01")
        self.assertEqual(w["task"], "Catch the rotating locking rod")
        self.assertEqual(w["status"]["phase"], "inferring")
        self.assertIn("executor", w["status"]["phase_label"])
        self.assertTrue(w["status"]["has_live_frames"])
        for cam in ("scene", "left_wrist", "right_wrist"):
            self.assertIn(cam, w["status"]["cameras"])

        # Live frame returns full JPEG and optional thumbnail (?w=360)
        img_res = client.get(
            "/api/live-frame", params={"run": w["run_id"], "camera": "scene"}
        )
        self.assertEqual(img_res.status_code, 200)
        self.assertEqual(img_res.headers["content-type"], "image/jpeg")
        thumb_res = client.get(
            "/api/live-frame",
            params={"run": w["run_id"], "camera": "left_wrist", "w": 320},
        )
        self.assertEqual(thumb_res.status_code, 200)
        self.assertEqual(thumb_res.headers["content-type"], "image/jpeg")
        self.assertLess(len(thumb_res.content), len(img_res.content))

        # Transition to executing step
        rec.on_call_end(tok)
        rec.on_event({"event": "step_start", "label": "move forward 80.0 mm"})
        w2 = client.get("/api/live-workers").json()["workers"][0]
        self.assertEqual(w2["status"]["phase"], "executing")
        self.assertIn("move forward 80.0 mm", w2["status"]["phase_label"])

        # Finished recording disappears from live wall
        rec.finish()
        self.assertEqual(client.get("/api/live-workers").json()["workers"], [])

    def test_combined_video_on_demand_stitch_and_cache(self):
        rec = MissionRecorder(str(self.recording))
        for i in range(3):
            rec.on_environment(
                {
                    "right_wrist": np.full((32, 32, 3), 40 + i * 20, dtype=np.uint8),
                    "scene": np.full((32, 32, 3), 120 + i * 20, dtype=np.uint8),
                    "left_wrist": np.full((32, 32, 3), 80 + i * 20, dtype=np.uint8),
                },
                0.1 * i,
                0.1 * i,
                10.0,
            )
        rec.finish()

        detail = self.client.get("/api/run", params={"run": self.run}).json()
        self.assertEqual(detail["combined"]["kind"], "environment")
        self.assertEqual(
            detail["combined"]["cameras"], ["scene", "left_wrist", "right_wrist"]
        )
        self.assertFalse(detail["combined"]["cached"])

        res = self.client.get(
            "/api/combined-video",
            params={"run": self.run, "kind": "environment", "download": 1},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers["content-type"], "video/mp4")
        self.assertIn(
            'attachment; filename="recording-1-combined.mp4"',
            res.headers.get("content-disposition", ""),
        )

        combined_file = self.recording / "env-combined.mp4"
        self.assertTrue(combined_file.is_file())
        reader = imageio.get_reader(combined_file)
        try:
            self.assertEqual(reader.count_frames(), 3)
            frame0 = reader.get_data(0)
            self.assertEqual(frame0.shape[:2], (32, 96))
        finally:
            reader.close()

        # Second request hits cache without re-encoding and supports HTTP Range
        mtime_before = combined_file.stat().st_mtime_ns
        detail2 = self.client.get("/api/run", params={"run": self.run}).json()
        self.assertTrue(detail2["combined"]["cached"])
        res_range = self.client.get(
            "/api/combined-video",
            params={"run": self.run, "kind": "environment"},
            headers={"Range": "bytes=0-15"},
        )
        self.assertEqual(res_range.status_code, 206)
        self.assertEqual(len(res_range.content), 16)
        self.assertEqual(combined_file.stat().st_mtime_ns, mtime_before)

    def test_recorder_finish_is_idempotent(self):
        rec = MissionRecorder(str(self.recording))
        rec.on_environment(
            {
                "scene": np.full((16, 16, 3), 100, dtype=np.uint8),
            },
            0.0,
            0.0,
            10.0,
        )
        first = rec.finish()
        second = rec.finish()
        self.assertEqual(first["frames"], 1)
        self.assertEqual(second["frames"], 1)
        self.assertEqual(
            first["environment"]["videos"], second["environment"]["videos"]
        )
        saved = json.loads((self.recording / "recording.json").read_text())
        self.assertEqual(saved["frames"], 1)
        self.assertEqual(saved["environment"]["videos"], first["environment"]["videos"])


if __name__ == "__main__":
    unittest.main()
