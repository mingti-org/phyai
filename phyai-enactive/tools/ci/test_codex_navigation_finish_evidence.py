import json

import numpy as np
import pytest

from enactive.runtime.inference.navigation.high_policy import (
    HighPolicyConfig,
    HighPolicyInput,
    build_high_policy,
)


@pytest.mark.parametrize(
    ("current_filtered", "cited_frame", "expect_stop"),
    [
        (True, "front_000000", False),
        (False, "front_000000", False),
        (False, "front_000001", True),
    ],
    ids=["filtered-current", "visible-history", "visible-current"],
)
def test_codex_finish_requires_current_observation(tmp_path, current_filtered, cited_frame, expect_stop):
    replay = tmp_path / "finish.json"
    replay.write_text(json.dumps({
        "output": [{
            "type": "function_call",
            "call_id": "finish",
            "name": "finish_navigation",
            "arguments": json.dumps({
                "reason": "Target visible.",
                "confidence": 0.99,
                "keyframe_ids": [cited_frame],
            }),
        }],
    }))
    planner = build_high_policy(HighPolicyConfig.from_mapping({
        "provider": "codex_agent",
        "codex_agent": {"response_path": str(replay), "strict": True},
    }))
    previous = np.full((8, 8, 3), 72, dtype=np.uint8)
    current = np.full_like(previous, 0 if current_filtered else 190)
    result = planner.plan(HighPolicyInput(
        episode_id="episode",
        scene_id="scene",
        step_id=1,
        instruction="Find the door.",
        rgb=current,
        state_xyzyaw=np.zeros(4),
        recent_rgbs=[previous] if current_filtered else [previous, current],
        recent_frame_indices=[0] if current_filtered else [0, 1],
        selected_history_indices=[0, 1],
        rollout_metrics={"debug_dir": str(tmp_path), "history_buffer_frames": 2},
    ))

    assert result.enabled
    assert result.debug["finish_keyframe_ids"] == [cited_frame]
    assert result.request_stop is expect_stop
    assert result.debug["current_finish_keyframe_ids"] == ([cited_frame] if expect_stop else [])
    if not expect_stop:
        assert result.task_mode == "verification"
        assert result.debug["finish_rejected_reason"] == "no_current_visual_evidence"
