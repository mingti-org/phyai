"""Student and teacher retain the same canonical sequence supervision."""
import pytest
import torch
from enactive.core.common.trajectory_distillation_collator import CurrentObservationCollator, TrajectoryDistillationCollator

def _episodes():
    episodes = []
    for episode, length in enumerate((2, 3)):
        identity = {"source": "test", "dataset_path": "test", "episode_index": episode}
        steps = []
        for step in range(length):
            steps.append({
                "sample_meta": {**identity, "step_index": step},
                "understander_images": torch.arange(4.).reshape(1, 4, 1, 1, 1),
                "understander_current_view_images": torch.full((1, 4, 1, 1, 1), 8.),
                "action_input": {"state": torch.tensor([[float(step)]]), "action": torch.ones(1, 2, 2),
                                 "action_mask": torch.ones(1, 2, 2, dtype=torch.bool)},
                "past_actions": torch.tensor([step]),
                "visual_memory_pixel_values_videos": torch.tensor([-999.]),
            })
        episodes.append({
            "sequence_steps": steps, "step_mask": torch.ones(length, dtype=torch.bool),
            "action_loss_mask": torch.ones(length, dtype=torch.bool),
            "sample_meta": {**identity, "kind": "trajectory_sequence", "step_index": 0,
                            "window_start": 0, "valid_length": length, "sequence_length": length,
                            "sequence_mode": "full_episode", "episode_length": length},
        })
    return episodes


def _base_collator(features):
    return {
        "sample_meta": [feature["sample_meta"] for feature in features],
        "action_input": {key: torch.cat([feature["action_input"][key] for feature in features])
                         for key in features[0]["action_input"]},
        "pixel_values": torch.cat([feature["understander_current_view_images"] for feature in features]),
        "history": torch.cat([feature["understander_images"] for feature in features]),
        "hist_actions": torch.cat([feature["past_actions"] for feature in features]),
        "visual_memory_pixel_values_videos": torch.ones(1),
    }


def test_two_views_share_episode_actions_and_current_views_not_history():
    features = _episodes()
    collator = TrajectoryDistillationCollator(CurrentObservationCollator(_base_collator),
                                             _base_collator, tbptt_segment_length=2)
    batch = collator(features)
    assert batch["step_mask"].tolist() == [[True, True, False], [True, True, True]]
    for student, teacher in zip(batch["sequence_steps"], batch["teacher_sequence_steps"]):
        assert student["action_input"] is teacher["action_input"]
        assert torch.equal(student["pixel_values"], teacher["pixel_values"])
        assert torch.equal(student["hist_actions"], teacher["hist_actions"])
        assert student["history"].shape[1] == 1 and teacher["history"].shape[1] == 4
        assert "visual_memory_pixel_values_videos" not in student
    assert features[0]["sequence_steps"][0]["understander_images"].shape[1] == 4
    assert "visual_memory_pixel_values_videos" in features[0]["sequence_steps"][0]


def test_two_views_reject_different_supervision():
    def corrupt(features):
        batch = _base_collator(features)
        batch["action_input"]["state"] = batch["action_input"]["state"] + 1
        return batch
    collator = TrajectoryDistillationCollator(_base_collator, corrupt, tbptt_segment_length=2)
    with pytest.raises(ValueError, match="action/state/normalization"):
        collator(_episodes())
