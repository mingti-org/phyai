"""Verify native Habitat renderer lifetimes on the configured CI scene."""

from __future__ import annotations

import os
from pathlib import Path
from threading import Thread

import pytest

from enactive.runtime.simulator.remote.habitat.service import HabitatFarmWorkerService, _worker_server
from enactive.runtime.simulator.remote.habitat.worker_client import HabitatFarmClient


def test_closing_habitat_slot_keeps_other_native_renderer_working() -> None:
    config_path = os.environ.get("HABITAT_CAMERA_TEST_CONFIG")
    if not config_path:
        pytest.skip("requires HABITAT_CAMERA_TEST_CONFIG with native Habitat scene assets")
    benchmark = Path(__file__).resolve().parents[2] / "benchmarks/Habitat-Navigation-Benchmark"
    service = HabitatFarmWorkerService(env_id="native-camera-test", default_client={
        "root": str(benchmark),
        "config_path": str(Path(config_path).resolve()),
        "eval_split": os.environ.get("HABITAT_CAMERA_TEST_SPLIT", "val_unseen"),
        "sim_gpu": int(os.environ.get("HABITAT_CAMERA_TEST_GPU", "0")),
        "num_episodes": 1,
    })
    service.start({"slots_per_worker": 2})
    with _worker_server(service, host="127.0.0.1", port=0) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        first, second = (HabitatFarmClient(worker_url=url, slot_index=index, timeout=90) for index in range(2))

        try:
            episode, = first.episodes()
            first.reset(episode)
            second.reset(episode)
            first.close()
            assert service.health()["active_slots"] == 1

            second.apply_actions({"stop": True})
            assert second.is_done()
            assert second.metrics()["last_action_trace"][-1]["action"] == 0
            assert set(second.get_observation()["rgb_views"]) == {"front", "left", "right", "rear"}
        finally:
            server.shutdown()
            thread.join(timeout=5)
            service.stop()
